# 在项目根目录执行 source("R/plot_style.R") 即可开始画图
# 如果需要还原, 用 old <- source("R/plot_style.R")$value 加载, 结束后 theme_set(old)
# 示例见 devtools/plot_examples.R
library(ggplot2)
stopifnot("自动配色需要 ggplot2 >= 4.0.0" = packageVersion("ggplot2") >= "4.0.0")

# 可按名字取色, 例如 geom_line(colour = eff_cols["teal"])
eff_cols <- c(
  blue = "#2864B7", orange = "#D66A29", teal = "#008579", purple = "#8056AF",
  gold = "#B88A13", rose = "#C4496C", sky = "#4699C5", slate = "#505F76"
)
eff_seq <- c("#E6F5EF", "#8FD5C2", "#30A6AB", "#2567A2", "#172F60")

# grid 指要保留的网格对应的轴, y 为水平线, x 为竖线
theme_eff <- function(grid = c("y", "x", "both", "none"), base_size = 12,
                      base_family = if (Sys.info()[["sysname"]] == "Darwin") "Hiragino Sans GB" else "sans",
                      palette = eff_cols) {
  grid <- match.arg(grid)
  heading <- if (base_family == "Hiragino Sans GB") "Hiragino Sans GB W6" else base_family
  discrete <- function(n) {
    if (n <= length(palette)) unname(palette[seq_len(n)]) else grDevices::hcl.colors(n, "Dark 3")
  }
  continuous <- scales::pal_gradient_n(eff_seq)
  rule <- element_line(colour = "#DFE6EC", linewidth = 0.35)

  theme_minimal(base_size, base_family, header_family = heading, ink = "#192F49") +
    theme(
      palette.colour.discrete = discrete, palette.fill.discrete = discrete,
      palette.colour.continuous = continuous, palette.fill.continuous = continuous,
      geom = element_geom(ink = "#235994", accent = "#CD582B", linewidth = 0.78, pointsize = 2),
      panel.grid.minor = element_blank(),
      panel.grid.major.x = if (grid %in% c("x", "both")) rule else element_blank(),
      panel.grid.major.y = if (grid %in% c("y", "both")) rule else element_blank(),
      panel.spacing = grid::unit(1.1, "lines"),
      axis.text = element_text(size = rel(0.85), colour = "#50657A"),
      axis.title = element_text(size = rel(0.9), colour = "#354D65"),
      axis.title.x = element_text(margin = margin(t = 8)),
      axis.title.y = element_text(margin = margin(r = 8)),
      plot.title.position = "plot", plot.caption.position = "plot",
      plot.title = element_text(size = rel(1.45), face = "bold", margin = margin(b = 6)),
      plot.subtitle = element_text(size = rel(0.95), colour = "#50657A", margin = margin(b = 12)),
      plot.caption = element_text(size = rel(0.78), colour = "#61768A", margin = margin(t = 10)),
      plot.margin = margin(16, 20, 14, 16),
      legend.position = "top", legend.justification = "left",
      legend.margin = margin(b = 6), legend.key.width = grid::unit(1.5, "lines"),
      legend.text = element_text(size = rel(0.85)), legend.title = element_text(size = rel(0.9)),
      strip.background = element_rect(fill = "#EFF4F8", colour = NA),
      strip.text = element_text(face = "bold", size = rel(0.9), margin = margin(5, 6, 5, 6))
    )
}

# 用 aes(fill = factor(sign(ret))) 映射收益率, up_red = FALSE 切换为绿涨红跌
scale_fill_change <- function(up_red = TRUE, ..., name = NULL, aesthetics = "fill") {
  colours <- c("#008477", "#91A0B0", "#D54B42")
  scale_fill_manual(
    values = setNames(if (up_red) colours else rev(colours), c("-1", "0", "1")),
    labels = c("-1" = "下跌", "0" = "持平", "1" = "上涨"),
    name = name, aesthetics = aesthetics, ...
  )
}

# 传入长表和不加引号的列名, 每个 (x, y) 一行, 也可以直接传入矩阵
# 例如 eff_heatmap(cor(mtcars), midpoint = 0, limits = c(-1, 1))
# midpoint 留空适合频数, 设为 0 适合收益率, 相关系数可再指定 limits = c(-1, 1)
# labels 接受格式化函数, 例如 scales::label_percent(accuracy = 0.1)
eff_heatmap <- function(data, x, y, value, midpoint = NULL, limits = NULL, labels = NULL) {
  if (is.matrix(data)) {
    cells <- as.data.frame(as.table(data))
    names(cells) <- c("row", "col", "z")
    cells$row <- factor(cells$row, levels = rev(levels(cells$row)))
    return(eff_heatmap(cells, col, row, z, midpoint, limits, labels))
  }
  gradient <- if (is.null(midpoint)) {
    scale_fill_gradientn(colours = eff_seq, limits = limits, na.value = "#E4E8ED")
  } else {
    scale_fill_gradient2(
      low = "#215A9D", mid = "#FAF9F5", high = "#BC3F32",
      midpoint = midpoint, limits = limits, na.value = "#E4E8ED"
    )
  }
  p <- ggplot(data, aes({{ x }}, {{ y }}, fill = {{ value }})) +
    geom_tile(colour = "white", linewidth = 0.55) +
    gradient + labs(x = NULL, y = NULL, fill = NULL) +
    theme(panel.grid.major.y = element_blank(), panel.grid.major.x = element_blank(),
          legend.position = "bottom")

  if (!is.null(labels)) {
    # 根据最终填色的亮度切换文字颜色
    contrast <- function(fill) {
      light <- c(0.299, 0.587, 0.114) %*% grDevices::col2rgb(fill)
      ifelse(as.vector(light) < 145, "white", "#14283C")
    }
    p <- p + geom_text(
      aes(label = .env$labels({{ value }}), colour = after_scale(contrast(fill))),
      size = 3.5, na.rm = TRUE
    )
  }
  p
}

.eff_distribution <- function(data, x, y) {
  ggplot(data, aes(as.factor({{ x }}), {{ y }},
                   colour = as.factor({{ x }}), fill = as.factor({{ x }}))) +
    labs(x = NULL) + guides(colour = "none", fill = "none")
}

# x 为分组列, y 为数值列, points = TRUE 叠加原始观测并隐藏重复的离群点标记
eff_boxplot <- function(data, x, y, points = FALSE) {
  .eff_distribution(data, {{ x }}, {{ y }}) +
    geom_boxplot(width = 0.55, alpha = 0.22, linewidth = 0.65,
                 outlier.shape = if (points) NA else 19) +
    (if (points) .eff_points())
}

# 各组小提琴的最大宽度相同, 内嵌箱体显示四分位数和中位数
eff_violin <- function(data, x, y, points = FALSE) {
  .eff_distribution(data, {{ x }}, {{ y }}) +
    geom_violin(scale = "width", alpha = 0.26, linewidth = 0.55) +
    (if (points) .eff_points()) +
    geom_boxplot(width = 0.12, fill = "white", linewidth = 0.55, outlier.shape = NA)
}

.eff_points <- function() {
  geom_point(position = position_jitter(width = 0.13, height = 0, seed = 42), size = 1.3, alpha = 0.45)
}

theme_set(theme_eff())
