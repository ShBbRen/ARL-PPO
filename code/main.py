import argparse
import os
import random
import time
from collections import deque
from distutils.util import strtobool

import gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter
from pong import make_env
from ppo import PPO
import datetime

def parse_args():
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="ppo",
        help="the name of this experiment")
    parser.add_argument("--results-dir", type=str, default="results",
        help="directory used to store tensorboard runs")
    parser.add_argument("--lr", type=float, default=2.5e-4,
        help="the learning rate of the optimizer")
    parser.add_argument("--seed", type=int, default=1,
        help="seed of the experiment")
    parser.add_argument("--total-timesteps", type=int, default=4000000,
        help="total timesteps of the experiments")
    parser.add_argument("--torch-deterministic", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="if toggled, `torch.backends.cudnn.deterministic=False`")

    # Algorithm specific arguments
    parser.add_argument("--num-envs", type=int, default=8,
        help="the number of parallel game environments")
    parser.add_argument("--num-steps", type=int, default=128,
        help="the number of steps to run in each environment per policy rollout")

    parser.add_argument("--gae", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="Use GAE for advantage computation")
    parser.add_argument("--gamma", type=float, default=0.99,
        help="the discount factor gamma")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
        help="the lambda for the general advantage estimation")
    parser.add_argument("--update-epochs", type=int, default=4,
        help="the K epochs to update the policy")
    parser.add_argument("--clip-coef", type=float, default=0.1,
        help="the surrogate clipping coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.5,
        help="the value function loss coefficient")
    parser.add_argument("--norm-adv", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="normalize advantages in each minibatch")
    parser.add_argument("--orthogonal-init", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="use orthogonal initialization with layer-wise output scales")
    parser.add_argument("--num-minibatches", type=int, default=4,
        help="the number of minibatches for each PPO update")
    parser.add_argument("--grad-clip", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="use global gradient clipping")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
        help="the maximum global gradient norm when gradient clipping is enabled")


    args = parser.parse_args()
    args.batch_size = int(args.num_envs * args.num_steps)
    assert args.batch_size % args.num_minibatches == 0, "batch_size must be divisible by num_minibatches"
    args.minibatch_size = args.batch_size // args.num_minibatches
    # fmt: on
    return args


if __name__ == "__main__":
    args = parse_args()
    unique_token = "{}_seed{}_{}".format(args.name, args.seed, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    os.makedirs(args.results_dir, exist_ok=True)
    writer = SummaryWriter(os.path.join(args.results_dir, unique_token))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # env setup
    envs = make_env(args.num_envs)

    agent = PPO(args, envs.single_action_space.n)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    avg_returns = deque(maxlen=20)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs = torch.Tensor(envs.reset()).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    num_updates = args.total_timesteps // args.batch_size

    for update in range(1, num_updates + 1):
        for step in range(0, args.num_steps):
            global_step += 1 * args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, done, info = envs.step(action.cpu().numpy())
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done).to(device)

            for idx, d in enumerate(done):
                if d:
                    print(f"global_step={global_step}, episodic_return={info['r'][idx]}")
                    avg_returns.append(info["r"][idx])
                    writer.add_scalar("avg_episodic_return", np.average(avg_returns), global_step)
                    writer.add_scalar("episodic_return", info["r"][idx], global_step)
                    writer.add_scalar("episodic_length", info["l"][idx], global_step)

        # bootstrap value if not done
        advantages, returns = agent.calculate_gae(rewards, values, dones, next_obs, next_done)

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape).long()
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        loss_dict = agent.train(b_obs, b_logprobs, b_actions, b_advantages, b_returns, b_values)

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        for k, v in loss_dict.items():
            writer.add_scalar("losses/" + k, v, global_step)

        print("FPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("FPS", int(global_step / (time.time() - start_time)), global_step)

    envs.close()
    writer.close()
