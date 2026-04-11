# 高级强化学习-2026春-大作业一

## 作业内容

优化PPO算法。

## 作业描述

### 环境描述

本次作业的环境为[Atari游戏](https://www.gymlibrary.dev/environments/atari/)中的[Pong](https://www.gymlibrary.dev/environments/atari/pong/)环境，你可以阅读上述链接获取该环境的有关信息。

### 任务描述

在本次作业中，你将在已经实现的PPO框架上尝试加入一些实现技巧，达到更好的收敛性能，你可以在这个[Blog](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details)中找到有关PPO的各种实现细节和技巧。

请完成：

1. 补充`PPO.py`中的`train`和`calculate_gae`代码。
2. 请新加入该[Blog](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details)中提到的技巧（**至少包含三种**），尝试得到更优的性能曲线。（有一些技巧已经包含在实现中，例如**Atari环境相关的技巧已经实现，你只需要重点关注`13 core implementation details`即可**。）
3. 使用你新实现的技巧得到性能曲线，同时**对比并分析每种技巧对性能的提升**，将得到的学习曲线放在一张图中展现结果，**至少需要包含5条性能曲线**。（例如你新加入了三种实现技巧，那么你最后的结果图中至少需要包含5条曲线，分别为原始PPO，三种技巧各自加入，以及一起加入的性能曲线。如果你实现了更多技巧，也只需要确保图中包含至少5条曲线即可。）
4. 进行更多探索，如：进行关键超参数的敏感性分析和重要算法设计的消融实验。


### 代码描述

代码文件夹code由`main.py`, `ppo.py`和`pong.py`组成，在开始之前，你需要先使用`bash install.sh`创建`conda`环境。

`main.py`：包含了代码的主要结构，包括算法参数设置、环境初始化、与环境交互并保存样本到回放池中等等，**你可以使用`python code/main.py --seed=2026`来运行框架**。

`ppo.py`: 包含了PPO算法，你需要在该文件中**完成PPO算法，并加入技巧提升性能**。

`pong.py`: 包含了`Pong-v5`环境。

运行后，你可以会看到一个创建的`results`文件夹，你可以使用`tensorboard --logdir=results`以监测实验指标。

### Tips

在8核机器上以`num_envs=16`训练1M步数需要花费1~2小时的时间，完整训练完4M步则需要6~8小时，你可以根据机器的具体配置调整`num_envs`参数，以便在更短时间内完成各种对比实验。

## 提交方式

完成的作业请在课程页面的上传文件接口处上传提交。上传的格式为一份压缩文件，命名为'学号\_姓名'的格式，例如'MG20370001\_张三.zip'。文件中需包含原始code文件夹中补充完善的所有文件，以及性能对比图'performance.png'和实验报告'Document.pdf' ，注意，请不要将实验保存的数据`result`放入提交的文件夹中，实验报告至少需要包含：

1. 你的基础PPO，以及改良PPO分别使用了哪些技巧。
2. 这些技巧对PPO性能影响如何。
3. 更多进一步探索，如超参数敏感性分析或算法设计的消融实验。

文档模板参见'Document2.tex'和'Document2.pdf'。 
