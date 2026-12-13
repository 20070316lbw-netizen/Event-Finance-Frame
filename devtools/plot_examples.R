# 从项目根目录运行 source("devtools/plot_examples.R"), 然后输入图名预览
# 这里全是模拟数据, 日常只需 source("R/plot_style.R")
source("R/plot_style.R")
set.seed(42)
pct <- scales::label_percent(accuracy = 0.1)

# 1 多组净值曲线, colour 和 fill 都会自动配色
nav <- expand.grid(day = 0:120, strategy = c("动量", "等权", "基准"))
market <- c(0, rnorm(120, 0.0005, 0.007))
nav$ret <- market + rnorm(nrow(nav), rep(c(0.001, 0.0004, 0), each = 121), 0.004)
nav$ret[nav$day == 0] <- 0
nav$net <- ave(1 + nav$ret, nav$strategy, FUN = cumprod)
p_nav <- ggplot(nav, aes(day, net, colour = strategy)) +
  geom_line() +
  labs(title = "策略净值", x = "交易日", y = NULL, colour = NULL)

# 2 事件窗口, 阴影为模拟路径均值的逐点 95% 置信区间
event <- data.frame(day = -10:15)
paths <- replicate(100, cumsum(rnorm(26, ifelse(event$day == 0, 0.018, 0), 0.009)))
event$car <- rowMeans(paths)
event$band <- 1.96 * apply(paths, 1, sd) / sqrt(ncol(paths))
p_event <- ggplot(event, aes(day, car)) +
  geom_hline(yintercept = 0, colour = eff_cols["slate"], linewidth = 0.4) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = eff_cols["orange"]) +
  geom_ribbon(aes(ymin = car - band, ymax = car + band), fill = eff_cols["blue"], alpha = 0.16) +
  geom_line() + scale_y_continuous(labels = pct) +
  labs(title = "累计异常收益", subtitle = "虚线为公告日, 阴影为 95% 置信区间",
       x = "相对交易日", y = NULL)

# 3 涨跌柱图, scale_fill_change(up_red = FALSE) 切换为绿涨红跌
monthly <- data.frame(month = 1:12, ret = rnorm(12, 0.005, 0.03))
p_change <- ggplot(monthly, aes(month, ret, fill = factor(sign(ret)))) +
  geom_col(width = 0.7) + scale_fill_change() +
  geom_hline(yintercept = 0, colour = eff_cols["slate"], linewidth = 0.4) +
  scale_x_continuous(breaks = 1:12) + scale_y_continuous(labels = pct) +
  labs(title = "月度收益率", x = "月份", y = NULL)

# 4 散点与回归线, 两个方向都保留网格
stocks <- data.frame(score = rnorm(400))
stocks$ret <- 0.009 * stocks$score + rnorm(400, sd = 0.035)
stocks$group <- cut(stocks$score, quantile(stocks$score, 0:5 / 5),
                    labels = paste0("Q", 1:5), include.lowest = TRUE)
p_scatter <- ggplot(stocks, aes(score, ret)) +
  geom_point(alpha = 0.4, size = 1.6) +
  geom_smooth(method = "lm", formula = y ~ x, linewidth = 0.9) +
  scale_y_continuous(labels = pct) + theme_eff(grid = "both") +
  labs(title = "因子暴露与未来收益", subtitle = "线性拟合及 95% 置信区间",
       x = "因子标准分", y = "未来 5 日收益率")

# 5 箱型图, 叠加样本点
p_box <- eff_boxplot(stocks, group, ret, points = TRUE) +
  scale_y_continuous(labels = pct) +
  labs(title = "分组收益分布", subtitle = "每个点代表一只股票", y = "未来 5 日收益率")

# 6 小提琴图, 内嵌窄箱型图
p_violin <- eff_violin(stocks, group, ret) +
  scale_y_continuous(labels = pct) +
  labs(title = "分组收益密度", subtitle = "各组按最大宽度归一化", y = "未来 5 日收益率")

# 7 相关矩阵, 以 0 为中点并固定不同图之间的色域
factors <- data.frame(动量 = stocks$score, 反转 = -stocks$score + rnorm(400),
                      波动 = abs(stocks$ret), 规模 = rnorm(400))
factors$流动性 <- 0.6 * factors$规模 + rnorm(400)
p_cor <- eff_heatmap(cor(factors), midpoint = 0, limits = c(-1, 1),
                     labels = scales::label_number(accuracy = 0.01)) +
  labs(title = "因子相关性")

# 8 长表热力图, 单向渐变
counts <- expand.grid(quarter = paste0("Q", 1:4), year = 2021:2025)
counts$n <- rpois(nrow(counts), 50 + 8 * (counts$year - 2021))
p_counts <- eff_heatmap(counts, quarter, year, n, labels = scales::label_number(accuracy = 1)) +
  labs(title = "各季度公告数量")

# 9 分面直方图, 各组共享横纵轴
p_hist <- ggplot(stocks, aes(ret, fill = group)) +
  geom_histogram(binwidth = 0.02, colour = "white", linewidth = 0.25, show.legend = FALSE) +
  facet_wrap(~ group, nrow = 1) +
  scale_x_continuous(labels = scales::label_percent(), breaks = c(-0.08, 0, 0.08),
                     guide = guide_axis(angle = 45)) +
  labs(title = "分组收益直方图", x = "未来 5 日收益率", y = "股票数")

# 10 生存曲线, 阶梯线表示样本退出
duration <- rexp(100, rate = 0.16)
survival <- data.frame(year = c(0, sort(duration)), prob = 100:0 / 100)
p_survival <- ggplot(survival, aes(year, prob)) +
  geom_step(colour = eff_cols["teal"]) +
  coord_cartesian(xlim = c(0, 10)) + scale_x_continuous(breaks = seq(0, 10, 2)) +
  scale_y_continuous(labels = scales::label_percent()) +
  labs(title = "样本生存曲线", x = "入样年数", y = "留存比例")

# 单图导出示例
# ggsave("event.png", p_event, width = 7, height = 4.5, dpi = 300)
# ggsave("event.pdf", p_event, width = 7, height = 4.5, device = grDevices::cairo_pdf)
