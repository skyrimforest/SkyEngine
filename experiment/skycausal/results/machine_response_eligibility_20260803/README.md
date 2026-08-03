# 机器故障专属动作 Eligibility 审计

- 20/20 cases 找到 branch point；
- 60 paired units；
- 等待维修：60/60；
- 源头等待：36/60；
- 单工序改派：60/60；
- 局部重调度：60/60；
- 四动作共同 eligible：36/60；
- runner errors：0。

复现：

- commit：`a1ec96b7ed6899c8c5667a3fd461559059a44591`；
- manifest：`dirty=false`；
- raw SHA256：
  `02aa23e78dc39a217f1766cc32124898a0aac4ea64f495dc3531bbcf726480b2`；
- deterministic gzip SHA256：
  `24e67abeba4c7c1ea8af25315912ce6638a0bc6b3031589c5cabdfe37ea6852a`。
