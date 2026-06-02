stable分支上，主要需要进行系统稳定性的测试，确保算法本身无问题，能正常运行。

问题在于，测试完毕之后需要迅速合并到原分支上，然后还有一部分的服务器开发工作。最后应该还需给一个提交版。




▎ stable 分支目标：验证系统能完整跑完一轮推理不崩溃，功能正常可用。                                                                                
▎ 流程：验证通过 → 直接 merge 回原分支 → 完成剩余服务器开发 → 出提交版。    

测试的目的还在于确保我之前给的docker file没有问题，能正常构建和运行。
主要就在这里：
/data1/home/wuhao/project/finalpro/MAPF
/data1/home/wuhao/project/finalpro/FJSP
你感觉我这两个部分怎么提交比较好？放到同一个仓库的不同分支下还是额外提供一个仓库对这俩算法库进行管理。

流程：

先测试当前系统本身的能力，

第二个是测试docker打包没问题，我主要的考虑是你写个脚本测试下打包，把后缀改成test0602，然后再跑一下系统本身的测试。


  建议：按 stable.md 的流程分三步                                                                                                                    
   
  1. 先跑 run.py 单机模式 — 用 greedy + astar + 全部 12 个 Assigner 逐个测一轮，验证引擎本身不崩                                                     
  2. 最后跑大横评 — 确认 HTTP 全链路通畅
  3. 再验证 Docker 构建 — 跑 docker build 测试所有 Dockerfile（engine + 4 fjsp + 2 mapf = 7 个 image）
