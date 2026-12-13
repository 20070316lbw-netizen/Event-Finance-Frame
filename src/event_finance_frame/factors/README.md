```Mermaid
flowchart TD
    A[(DuckDB)] --> B[SQL 提取原始数据]
    B --> C[MultiIndex DataFrame]
    C --> D[mom_family]
    C --> E[volatility_family]
    C --> F[volume_family]
    D --> G[注册临时视图]
    E --> G
    F --> G
    B --> H[生成基准键表]
    H --> I[SQL LEFT JOIN]
    G --> I
    I --> J[SQL 筛选与清洗]
    J --> K[(Parquet)]
```
