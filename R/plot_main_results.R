# 使用 R/plot_style.R 绘制 main.py 导出的 CSV 结果
# 在项目根目录先运行 uv run python main.py，再运行: Rscript R/plot_main_results.R

old_theme <- source("R/plot_style.R")$value
dir.create("R/out", showWarnings = FALSE, recursive = TRUE)

raw <- read.csv("R/out/main_results.csv", check.names = FALSE, fileEncoding = "UTF-8")
raw$label <- sprintf("%s (%d特征)", raw$feature_set, raw$n_features)

set_levels <- unique(raw$label)
method_levels <- c("raw", "pool", "event", "path", "event_path")
metric_cols <- c("terminal", "path", "due_terminal", "due_path", "width", "IS")
metric_labels <- c(
  terminal = "terminal (覆盖率)",
  path = "path (路径覆盖率)",
  due_terminal = "due_terminal (到期覆盖率)",
  due_path = "due_path (到期路径覆盖率)",
  width = "width (区间宽度)",
  IS = "IS (区间分数)"
)

df_37 <- raw[raw$label == set_levels[1], ]
df_48 <- raw[raw$label == set_levels[2], ]
# 确保按相同 method 顺序对齐后做差
df_37 <- df_37[match(method_levels, df_37$method), ]
df_48 <- df_48[match(method_levels, df_48$method), ]

# 宽表转长表（不额外依赖 tidyr）
df_long <- do.call(rbind, lapply(metric_cols, function(col) {
  data.frame(
    feature_set = factor(raw$label, levels = set_levels),
    method = factor(raw$method, levels = rev(method_levels)),
    metric = factor(metric_labels[[col]], levels = unname(metric_labels)),
    value = raw[[col]]
  )
}))

# 图 1：哑铃对比图（展示 theme_eff + eff_cols + 分面条）
df_seg <- merge(
  subset(df_long, feature_set == set_levels[1], select = c("method", "metric", "value")),
  subset(df_long, feature_set == set_levels[2], select = c("method", "metric", "value")),
  by = c("method", "metric"),
  suffixes = c("_base", "_plus")
)

n_sample <- format(df_37$n[1], big.mark = ",")
p_compare <- ggplot(df_long, aes(x = value, y = method)) +
  geom_segment(
    data = df_seg,
    aes(x = value_base, xend = value_plus, y = method, yend = method),
    inherit.aes = FALSE,
    colour = "#B8C4D0", linewidth = 0.9
  ) +
  geom_point(aes(colour = feature_set), size = 2.8) +
  facet_wrap(~ metric, scales = "free_x", ncol = 3) +
  scale_colour_manual(values = unname(eff_cols[c("blue", "orange")])) +
  labs(
    title = "不同方法在两组特征集上的表现对比",
    subtitle = sprintf("n = %s；连接线展示从 %s 到 %s 的变化方向", n_sample, set_levels[1], set_levels[2]),
    x = NULL, y = NULL, colour = "特征集",
    caption = "数据来源：R/out/main_results.csv｜绘图样式：R/plot_style.R"
  ) +
  theme_eff(grid = "x", base_size = 11) +
  theme(axis.text.x = element_text(size = rel(0.8)))

ggsave("R/out/metrics_compare.png", p_compare, width = 10.5, height = 5.8, dpi = 180, bg = "white")

# 图 2：差值热力图（展示 eff_heatmap + 发散配色 + 自动反色文字）
delta_mat <- as.matrix(df_48[, metric_cols] - df_37[, metric_cols])
rownames(delta_mat) <- method_levels
max_abs <- max(abs(delta_mat))

p_delta <- eff_heatmap(
  delta_mat,
  midpoint = 0,
  limits = c(-max_abs, max_abs),
  labels = function(x) sprintf("%+.4f", x)
) +
  labs(
    title = sprintf("指标变化（%s - %s）", set_levels[2], set_levels[1]),
    subtitle = "正值（红）表示升高，负值（蓝）表示降低；对 IS 与 width 而言越低通常越好",
    caption = "数据来源：R/out/main_results.csv｜绘图函数：eff_heatmap()"
  ) +
  theme(
    axis.text.x = element_text(angle = 0, hjust = 0.5),
    legend.key.width = grid::unit(3.2, "lines")
  )

ggsave("R/out/delta_heatmap.png", p_delta, width = 8.4, height = 4.6, dpi = 180, bg = "white")

theme_set(old_theme)
cat("Saved:\n  R/out/metrics_compare.png\n  R/out/delta_heatmap.png\n")
