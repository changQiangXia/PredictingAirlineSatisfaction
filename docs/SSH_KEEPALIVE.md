# Mac + zsh 连 AutoDL：连接保持与任务守护

> 参考：AutoDL 官方文档《守护进程(开后台)》 https://www.autodl.com/docs/daemon/
> 结论先说：**"连接断开"要分两层处理**——(1) 让 SSH 空闲连接不被 NAT/防火墙掐掉（客户端 keepalive）；
> (2) 让任务在连接真的断了以后也不死（screen/tmux/nohup）。两层都做才稳。

## 1. 客户端 keepalive（Mac 侧，治"离开一会儿就断开"）

编辑 `~/.ssh/config`（没有就新建），把 AutoDL 的连接信息写成一段：

```sshconfig
Host autodl
    HostName <你的实例地址，例如 region-xx.autodl.com>
    Port <你的 SSH 端口>
    User root
    ServerAliveInterval 30     # 每 30 秒发一个探测包，防止空闲被 NAT 判定超时
    ServerAliveCountMax 6      # 连续 6 次没响应（3 分钟）才断开
    TCPKeepAlive yes
    IPQoS lowdelay throughput
```

之后用 `ssh autodl` 即可。如果不改配置，等价写法：

```bash
ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -p <端口> root@<地址>
```

要点：
- 家用/公司路由器与云厂商 NAT 常在 5–10 分钟无流量时回收映射，`ServerAliveInterval` 是最标准的解法；
- 不要依赖 `zsh` 的 `unsetopt`/`setopt` 参数（那是 shell 行为，不解决 TCP 空闲回收）；
- 想进一步抗网络切换（Wi-Fi→热点、休眠唤醒），可以两端装 `mosh`（服务端 `apt-get install -y mosh`），
  但 AutoDL 容器里需要放行 UDP 端口，官方文档未提供，属于可选进阶。

## 2. 服务端任务守护（治"断开后任务被打死"）

AutoDL 官方推荐三种：`screen`、`tmux`、JupyterLab 终端。

### screen（本机已装，已配好 UTF-8）

```bash
screen -S work          # 新建会话
# 在会话里跑任务；Ctrl+A 然后按 D  = detach（离开但任务不死）
screen -ls              # 查看所有会话
screen -U -r work       # 恢复（-U 强制 UTF-8，避免中文乱码）
Ctrl+D                  # 退出会话（会话内程序需先 Ctrl+C 结束）
```

本机已写入 `~/.screenrc`：`defutf8 on / defencoding UTF-8 / encoding UTF-8 UTF-8`（Mac 端是 UTF-8，不用官方文档里给 Windows GBK 的那套）。

### tmux（本机已装）

```bash
tmux new -s work        # 新建
Ctrl+B 然后按 D         # detach
tmux ls ; tmux a -t work   # 列出 / 恢复
```

### 脚本/训练（无需交互）

```bash
setsid bash -c 'cd /path && python train.py > train.log 2>&1' < /dev/null &
```

本项目所有长任务（TabPFN/RealMLP/LGBM/栈）都用 `setsid + 日志重定向` 启动，
并且训练脚本支持**逐折 checkpoint**（崩溃/重启最多损失当前一折），因此断线不影响进度。

## 3. 日志与查看

```bash
tail -f logs/xxx.out        # 断线重连后继续看
nvidia-smi                  # 确认 GPU 仍在跑
ps -eo pid,etime,cmd | grep python
```

## 4. 检查清单

- [ ] `~/.ssh/config` 里加了 `ServerAliveInterval 30`（本节第 1 条）
- [ ] 交互式工作用 `screen -U -r work` / `tmux a -t work`
- [ ] 长时间训练用 `setsid ... > log 2>&1 &`，且脚本带逐折 checkpoint
- [ ] 离开前 `screen -ls` / `nvidia-smi` 确认任务在跑、日志在动
