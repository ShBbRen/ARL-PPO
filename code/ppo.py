import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class ActorCritic(nn.Module):
    def __init__(self, action_dim, orthogonal_init=False):
        super(ActorCritic, self).__init__()
        conv1 = nn.Conv2d(4, 32, 8, stride=4)
        conv2 = nn.Conv2d(32, 64, 4, stride=2)
        conv3 = nn.Conv2d(64, 64, 3, stride=1)
        fc = nn.Linear(64 * 7 * 7, 512)
        actor = nn.Linear(512, action_dim)
        critic = nn.Linear(512, 1)

        if orthogonal_init:
            conv1 = layer_init(conv1)
            conv2 = layer_init(conv2)
            conv3 = layer_init(conv3)
            fc = layer_init(fc)
            actor = layer_init(actor, std=0.01)
            critic = layer_init(critic, std=1.0)

        self.network = nn.Sequential(
            conv1,
            nn.ReLU(),
            conv2,
            nn.ReLU(),
            conv3,
            nn.ReLU(),
            nn.Flatten(),
            fc,
            nn.ReLU(),
        )
        self.actor = actor
        self.critic = critic

    def forward(self, x):
        hidden = self.network(x / 255.0)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        return probs, self.critic(hidden)

    def get_value(self, x):
        hidden = self.network(x / 255.0)
        return self.critic(hidden)

    def get_action_and_value(self, x, action=None):
        hidden = self.network(x / 255.0)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), self.critic(hidden)

class PPO(object):
    def __init__(self, args, action_dim):
        self.action_dim = action_dim
        self.num_steps = args.num_steps
        self.gamma = args.gamma
        self.gae = args.gae
        self.gae_lambda = args.gae_lambda
        self.update_epochs = args.update_epochs
        self.clip_coef = args.clip_coef
        self.vf_coef = args.vf_coef
        self.minibatch_update = args.minibatch_update
        self.num_minibatches = args.num_minibatches
        self.minibatch_size = args.batch_size // args.num_minibatches
        self.grad_clip = args.grad_clip
        self.max_grad_norm = args.max_grad_norm

        self.args = args
        self.ac = ActorCritic(action_dim, orthogonal_init=args.orthogonal_init).to(device)
        self.optimizer = optim.Adam(self.ac.parameters(), lr=args.lr)
    
    def get_action_and_value(self, x):
        action, logprob, value = self.ac.get_action_and_value(x)
        return action, logprob, value

    def calculate_gae(self, rewards, values, dones, last_obs, last_done):
        # last_obs: 最后一步观测，
        # last_done: 最后一步环境done信息
        advantages = torch.zeros_like(rewards).to(device)
        with torch.no_grad():
            next_value = self.ac.get_value(last_obs).reshape(-1)

        if self.gae:
            lastgaelam = 0
            for t in reversed(range(self.num_steps)):
                if t == self.num_steps - 1:
                    next_non_terminal = 1.0 - last_done
                    next_values = next_value
                else:
                    next_non_terminal = 1.0 - dones[t + 1]
                    next_values = values[t + 1]
                delta = rewards[t] + self.gamma * next_values * next_non_terminal - values[t]
                lastgaelam = delta + self.gamma * self.gae_lambda * next_non_terminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + values
        else:
            returns = torch.zeros_like(rewards).to(device)
            for t in reversed(range(self.num_steps)):
                if t == self.num_steps - 1:
                    next_non_terminal = 1.0 - last_done
                    next_return = next_value
                else:
                    next_non_terminal = 1.0 - dones[t + 1]
                    next_return = returns[t + 1]
                returns[t] = rewards[t] + self.gamma * next_non_terminal * next_return
            advantages = returns - values

        return advantages, returns

    def train(self, obs, logprobs, actions, advantages, returns, values):
        loss = torch.tensor(0.0, device=device)
        pg_loss = torch.tensor(0.0, device=device)
        v_loss = torch.tensor(0.0, device=device)
        old_approx_kl = torch.tensor(0.0, device=device)
        approx_kl = torch.tensor(0.0, device=device)
        clipfrac = 0.0
        batch_size = obs.shape[0]
        batch_indices = np.arange(batch_size)

        for _ in range(self.update_epochs):
            if self.minibatch_update:
                np.random.shuffle(batch_indices)
                batch_slices = [
                    batch_indices[start:start + self.minibatch_size]
                    for start in range(0, batch_size, self.minibatch_size)
                ]
            else:
                batch_slices = [slice(None)]

            for batch_idx in batch_slices:
                batch_obs = obs[batch_idx]
                batch_actions = actions[batch_idx].long().view(-1)
                batch_logprobs = logprobs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]

                _, newlogprob, newvalue = self.ac.get_action_and_value(batch_obs, batch_actions)
                logratio = newlogprob - batch_logprobs
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > self.clip_coef).float().mean().item()

                pg_loss1 = -batch_advantages * ratio
                pg_loss2 = -batch_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                v_loss = 0.5 * F.mse_loss(newvalue, batch_returns)
                loss = pg_loss + self.vf_coef * v_loss

                self.optimizer.zero_grad()
                loss.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.ac.parameters(), self.max_grad_norm)
                self.optimizer.step()

        y_pred, y_true = values.detach().cpu().numpy(), returns.detach().cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
                
        loss_dict = {
            "loss": loss.item(),
            "policy_loss": pg_loss.item(),
            "value_loss": v_loss.item(),
            "old_approx_kl": old_approx_kl.item(),
            "approx_kl": approx_kl.item(),
            "clipfrac": clipfrac,
            "explained_variance": explained_var,
        }
        
        return loss_dict
