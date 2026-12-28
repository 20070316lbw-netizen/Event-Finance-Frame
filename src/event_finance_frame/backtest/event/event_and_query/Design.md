### 事件定义与事件队列（Event & Event Queue）


MarketEvent：新行情到达（如新的 Bar 或 Tick）

SignalEvent：策略产生的买卖意向（标的、方向、强度/目标权重、时间戳）

OrderEvent：发给券商/撮合引擎的委托单（标的、数量、市价/限价、方向）

FillEvent：实际成交回报（成交价、成交量、手续费、滑点、时间戳）
