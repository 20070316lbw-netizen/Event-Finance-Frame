# 在绘图脚本开头使用 source("Rstyle.R")


library(ggplot2)

# 常用单色快捷名
Q_NAVY  <- "#154A69"  # 主色：深海蓝
Q_RED   <- "#AA503C"  # 强调色：克制砖红
Q_TEAL  <- "#2E8B7D"  # 辅助色：深青绿
Q_GOLD  <- "#C89B3C"  # 辅助色：低饱和琥珀金
Q_SLATE <- "#728694"  # 中性色：灰蓝（次要线/参考线）
Q_BG    <- "#FAFCFD"  # 画布底色：极浅冷白
Q_TEXT  <- "#15384D"  # 深海蓝文字
Q_MUTED <- "#5D7382"  # 副标题/说明文字：灰蓝
Q_NA    <- "#D5D5D5"  # 热力图缺失值用浅灰色

# 多分组离散配色表（6 组以内直接够用，箱线图/折线图/散点图通用）
Q_PALETTE <- c(
  Q_NAVY,   # 深海蓝
  Q_RED,    # 砖红
  Q_TEAL,   # 青绿
  Q_GOLD,   # 琥珀金
  Q_SLATE,  # 灰蓝
  "#6B5B8A" # 低饱和暮紫
)


# 通用主题：theme_quant()
# 适用：箱线图、折线图、散点图、柱状图

theme_quant <- function(base_size = 12, legend_pos = "top") {
  theme_classic(base_size = base_size) +
    theme(
      plot.background  = element_rect(fill = Q_BG, color = NA),
      panel.background = element_rect(fill = Q_BG, color = NA),
      panel.grid.major.y = element_line(color = "#E4EDF2", linewidth = 0.4),
      axis.line        = element_line(color = "#304959", linewidth = 0.5),
      axis.ticks       = element_line(color = "#304959", linewidth = 0.4),
      axis.text        = element_text(color = "#253C4A"),
      axis.title       = element_text(color = Q_TEXT, face = "bold"),
      plot.title       = element_text(color = Q_TEXT, face = "bold", size = base_size + 2.5, margin = margin(b = 4)),
      plot.subtitle    = element_text(color = Q_MUTED, size = base_size - 1.5, margin = margin(b = 10)),
      legend.position  = legend_pos,
      legend.background = element_rect(fill = Q_BG, color = NA),
      legend.key       = element_rect(fill = Q_BG, color = NA),
      legend.title     = element_text(color = Q_TEXT, face = "bold"),
      legend.text      = element_text(color = "#253C4A"),
      plot.margin      = margin(14, 16, 12, 14)
    )
}

# 热力图专用主题：theme_quant_heatmap()（去掉坐标轴线和网格）
theme_quant_heatmap <- function(base_size = 11, x_angle = 90) {
  theme_minimal(base_size = base_size) +
    theme(
      plot.background  = element_rect(fill = Q_BG, color = NA),
      panel.background = element_rect(fill = Q_BG, color = NA),
      panel.grid       = element_blank(),
      plot.title       = element_text(color = Q_TEXT, face = "bold", size = base_size + 3, hjust = 0.5, margin = margin(b = 4)),
      plot.subtitle    = element_text(color = Q_MUTED, size = base_size - 1, hjust = 0.5, margin = margin(b = 12)),
      axis.title       = element_text(color = "#253C4A", face = "bold"),
      axis.text.x      = element_text(angle = x_angle, hjust = 1, vjust = ifelse(x_angle == 90, 0.5, 1), color = "#253C4A"),
      axis.text.y      = element_text(color = "#253C4A"),
      legend.position  = "top",
      legend.title     = element_text(color = Q_TEXT, face = "bold", size = base_size - 1),
      plot.margin      = margin(16, 18, 14, 16)
    )
}


# 配色函数（直接 + 到 ggplot 上)
# (A) 箱线图 / 折线图 / 散点图：多组配色
# 用命名向量固定各组颜色, 如 values = c("策略" = Q_NAVY, "基准" = Q_SLATE)
scale_color_quant <- function(..., values = Q_PALETTE) {
  scale_color_manual(values = values, ...)
}

scale_fill_quant <- function(..., values = Q_PALETTE) {
  scale_fill_manual(values = values, ...)
}

# (B) 热力图配色 1：单色深海蓝渐变（非负数据：方差分解/溢出/权重矩阵）
scale_fill_heat_blue <- function(show_bar = FALSE, name = "", ..., na.value = Q_NA) {
  g <- if (show_bar) {
    guide_colorbar(barwidth = 13, barheight = 0.5, title.position = "top", title.hjust = 0.5)
  } else {
    "none"
  }
  scale_fill_gradientn(
    colours  = c("#F4F8FA", "#D2E3EC", "#8EB4C8", "#437591", "#154A69"),
    na.value = na.value,
    name     = name,
    guide    = g,
    ...
  )
}

# (C) 热力图配色 2：蓝-白-红双向发散（有正有负：相关系数矩阵 -1 ~ 1）
scale_fill_heat_div <- function(limits = c(-1, 1), name = "Corr", ..., na.value = Q_NA) {
  scale_fill_gradient2(
    low      = "#2B5C8F",
    mid      = "#F7F7F7",
    high     = "#C94A38",
    midpoint = 0,
    limits   = limits,
    na.value = na.value,
    name     = name,
    guide    = guide_colorbar(barwidth = 13, barheight = 0.5, title.position = "top", title.hjust = 0.5),
    ...
  )
}

# 收益率和回撤使用小数输入, 如 0.05 显示为 5%
scale_y_percent_quant <- function(..., accuracy = NULL) {
  scale_y_continuous(labels = scales::label_percent(accuracy = accuracy), ...)
}
