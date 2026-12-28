# 0001 历史材料

当前论文与实验入口见 [0001](../README.md)。这里的文件不参与当前实验。

- [working-paper](working-paper/README.md) 来自原 `paper_1`。中文工作论文汇总了旧版三条路线的结果。保留原始 PDF、简报、图表和核验材料。可用已有图表编译论文。仓库中仍有三条路线的 Parquet 缓存, 但缺少根目录下的 `route_{a,b,c}/outputs`, 无法直接重建全部图表。
- [prototype](prototype/) 来自原 `devtools/C`。这是 2023 年日频面板与五日路径标签的练习, 用样本内当日平均对数收益作为市场基准。特征和部分写入函数尚未实现, main.py 只演示随机输入的 MLP 前向计算。db.py 会重建同目录 test.duckdb 中的临时表。

归档的实验口径各自独立, 目录名 C 与旧稿中的 route_c 没有已核实的对应关系。
