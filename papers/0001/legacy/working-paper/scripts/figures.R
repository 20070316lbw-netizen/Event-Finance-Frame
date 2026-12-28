# Publication figures for the working paper.
# Run from project root: Rscript papers/0001/legacy/working-paper/scripts/figures.R
suppressPackageStartupMessages({
  library(ggplot2)
  library(grid)
  library(scales)
})
source("R/plot_style.R")
options(encoding = "UTF-8")

OUT <- "papers/0001/legacy/working-paper/figures"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

panel_pair <- function(p1, p2, file, width = 10.8, height = 4.5,
                       widths = c(1, 1.08), title = NULL) {
  grDevices::cairo_pdf(file, width = width, height = height, family = "Hiragino Sans GB")
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(layout = grid::grid.layout(
    1, 2, widths = grid::unit(widths, "null")
  )))
  grid::pushViewport(grid::viewport(layout.pos.row = 1, layout.pos.col = 1))
  grid::grid.draw(ggplotGrob(p1))
  grid::popViewport()
  grid::pushViewport(grid::viewport(layout.pos.row = 1, layout.pos.col = 2))
  grid::grid.draw(ggplotGrob(p2))
  grid::popViewport()
  grid::popViewport()
  grDevices::dev.off()
}

base_theme <- theme_eff(grid = "y", base_size = 11) +
  theme(
    plot.title = element_text(size = 13.2, face = "bold", margin = margin(b = 4)),
    plot.subtitle = element_text(size = 9.4, colour = "#50657A", margin = margin(b = 8)),
    legend.position = "top",
    legend.justification = "left",
    legend.text = element_text(size = 8.4),
    legend.title = element_text(size = 8.6),
    axis.text = element_text(size = 8.8),
    axis.title = element_text(size = 9.4),
    plot.margin = margin(10, 16, 8, 12)
  )

# ---------------------------------------------------------------------------
# Figure 1: event-window risk and conditional coverage (B5 base)
# ---------------------------------------------------------------------------
reg <- read.csv("papers/0001/legacy/working-paper/data/regime_descriptives.csv", stringsAsFactors = FALSE)
reg <- reg[reg$regime_label != "Total", ]
reg$regime <- factor(
  unname(c(Post_Filing = "披露后", Quiet = "安静期", Event_Due = "预计披露窗口")[reg$regime_label]),
  levels = c("披露后", "安静期", "预计披露窗口")
)

risk <- rbind(
  data.frame(regime = reg$regime, metric = "5 日收益标准差", value = reg$std_5d * 100),
  data.frame(regime = reg$regime, metric = "平均路径幅度", value = reg$mean_path_range * 100)
)
risk$metric <- factor(risk$metric, levels = c("5 日收益标准差", "平均路径幅度"))
p1 <- ggplot(risk, aes(regime, value, fill = metric)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62) +
  geom_text(aes(label = sprintf("%.1f", value)),
            position = position_dodge(width = 0.72), vjust = -0.35,
            size = 2.9, colour = "#354D65") +
  scale_fill_manual(values = c("5 日收益标准差" = unname(eff_cols["blue"]),
                               "平均路径幅度" = unname(eff_cols["orange"]))) +
  scale_y_continuous(limits = c(0, 7.3), breaks = seq(0, 7, 1),
                     expand = expansion(mult = c(0, 0.02))) +
  labs(title = "事件窗口的风险抬升", subtitle = "5 日收益标准差与平均路径幅度",
       x = NULL, y = "百分比 (%)", fill = NULL) +
  base_theme + theme(legend.position = "top")

term <- read.csv("route_c/outputs/exp1_terminal_summary.csv", stringsAsFactors = FALSE)
path <- read.csv("route_c/outputs/exp2_path_summary.csv", stringsAsFactors = FALSE)
regs <- c("披露后", "安静期", "预计披露窗口")
get_term <- function(cal) {
  r <- term[term$model == "B5_Base" & term$calibration == cal, ]
  c(r$post_cov * 100, r$quiet_cov * 100, r$due_cov * 100)
}
get_path <- function(cal) {
  r <- path[path$model == "B5_Base" & path$calibration == cal, ]
  c(r$post_path_cov * 100, r$quiet_path_cov * 100, r$due_path_cov * 100)
}
cov <- rbind(
  data.frame(regime = regs, track = "终点：Pooled", value = get_term("Pooled_NormCQR")),
  data.frame(regime = regs, track = "终点：Event-Mondrian", value = get_term("Event_Mondrian_NormCQR")),
  data.frame(regime = regs, track = "路径：终点区间", value = get_path("Terminal_NormCQR")),
  data.frame(regime = regs, track = "路径：Event-Mondrian", value = get_path("Event_Mondrian_Path_Sup"))
)
cov$regime <- factor(cov$regime, levels = regs)
cov$track <- factor(cov$track, levels = c("终点：Pooled", "终点：Event-Mondrian",
                                           "路径：终点区间", "路径：Event-Mondrian"))
p2 <- ggplot(cov, aes(regime, value, fill = track)) +
  geom_hline(yintercept = 90, linetype = "dashed", colour = "#505F76", linewidth = 0.45) +
  geom_col(position = position_dodge(width = 0.78), width = 0.68) +
  geom_text(aes(label = sprintf("%.1f", value)),
            position = position_dodge(width = 0.78), vjust = -0.35,
            size = 2.55, colour = "#354D65") +
  scale_fill_manual(values = c("终点：Pooled" = unname(eff_cols["slate"]),
                               "终点：Event-Mondrian" = unname(eff_cols["blue"]),
                               "路径：终点区间" = unname(eff_cols["orange"]),
                               "路径：Event-Mondrian" = unname(eff_cols["teal"]))) +
  scale_y_continuous(breaks = seq(70, 95, 5),
                     expand = expansion(mult = c(0, 0.02))) +
  coord_cartesian(ylim = c(66, 97)) +
  labs(title = "条件覆盖：Pooled 与 Event-Mondrian", subtitle = "B5 基准；虚线为 90% 名义覆盖",
       x = NULL, y = "覆盖率 (%)", fill = NULL) +
  base_theme + theme(legend.position = "top", legend.text = element_text(size = 7.5))
panel_pair(p1, p2, file.path(OUT, "fig3_event_risk_coverage.pdf"),
           width = 11.0, height = 4.6, widths = c(0.92, 1.18))

# ---------------------------------------------------------------------------
# Figure 2: terminal-path gap, first-passage timing, survival vs ABM
# ---------------------------------------------------------------------------
timing <- read.csv("route_b/outputs/phase2_breach_timing.csv", stringsAsFactors = FALSE)
timing$day_lab <- factor(paste0("第", timing$hold_day, "日"), levels = paste0("第", 1:5, "日"))
long_t <- rbind(
  data.frame(day = timing$day_lab, part = "盘中", value = timing$any_intraday_pct * 100),
  data.frame(day = timing$day_lab, part = "隔夜跳空", value = timing$any_overnight_pct * 100)
)
long_t$part <- factor(long_t$part, levels = c("盘中", "隔夜跳空"))
lab_t <- data.frame(day = timing$day_lab, total = timing$any_breach_pct * 100)
p1 <- ggplot() +
  geom_col(data = long_t, aes(day, value, fill = part), width = 0.62) +
  geom_text(data = lab_t, aes(day, total, label = sprintf("%.2f%%", total)),
            vjust = -0.4, size = 3.0, colour = "#354D65") +
  scale_fill_manual(values = c("盘中" = unname(eff_cols["blue"]),
                               "隔夜跳空" = unname(eff_cols["rose"]))) +
  scale_y_continuous(limits = c(0, 6.2), breaks = seq(0, 6, 1),
                     expand = expansion(mult = c(0, 0.02))) +
  labs(title = "首次越界的持有日分布", subtitle = "合计 18.34%；20.6% 首次越界发生在隔夜",
       x = "持有日", y = "占全部路径 (%)", fill = NULL) +
  base_theme + theme(legend.position = "top")

gap <- read.csv("route_b/outputs/phase2_gap_summary.csv", stringsAsFactors = FALSE)
surv <- rbind(
  data.frame(t = gap$horizon_days, series = "实测：等步", value = gap$km_two_surv * 100),
  data.frame(t = gap$horizon_days, series = "ABM：隐含波动率", value = gap$abm_imp_two_surv * 100),
  data.frame(t = gap$horizon_days, series = "ABM：已实现波动率", value = gap$abm_rel_two_surv * 100)
)
surv$series <- factor(surv$series, levels = c("实测：等步",
                                                "ABM：隐含波动率", "ABM：已实现波动率"))
p2 <- ggplot(surv, aes(t, value, colour = series, linetype = series)) +
  geom_hline(yintercept = 89.80, linetype = "dashed", colour = "#505F76", linewidth = 0.45) +
  annotate("text", x = 0.28, y = 90.7, label = "终点覆盖 89.80%", hjust = 0,
           size = 3.0, colour = "#505F76") +
  geom_line(linewidth = 0.8) + geom_point(size = 1.9) +
  scale_colour_manual(values = c("实测：等步" = unname(eff_cols["blue"]),
                                 "ABM：隐含波动率" = unname(eff_cols["orange"]),
                                 "ABM：已实现波动率" = unname(eff_cols["teal"]))) +
  scale_linetype_manual(values = c("实测：等步" = "solid", "ABM：隐含波动率" = "solid",
                                   "ABM：已实现波动率" = "dashed")) +
  scale_x_continuous(breaks = c(0.25, 0.5, 1, 2, 3, 4, 5),
                     labels = c("0.25", "0.5", "1", "2", "3", "4", "5"),
                     limits = c(0.15, 5.15), expand = expansion(mult = c(0, 0.01))) +
  scale_y_continuous(limits = c(77, 101), breaks = seq(80, 100, 5)) +
  labs(title = "路径生存与 ABM 基准", subtitle = "5 分钟收盘监控；虚线为终点 90% 覆盖率水平",
       x = "持有期（交易日）", y = "双边生存率 (%)", colour = NULL, linetype = NULL) +
  base_theme + theme(legend.position = "top", legend.text = element_text(size = 7.8),
                     legend.key.width = unit(1.1, "lines"))
panel_pair(p1, p2, file.path(OUT, "fig2_terminal_path_gap.pdf"),
           width = 11.0, height = 4.6, widths = c(0.93, 1.17))

# ---------------------------------------------------------------------------
# Figure 3: multi-horizon decay and 5-day terminal model comparison
# ---------------------------------------------------------------------------
mh <- read.csv("route_a/outputs/exp3_multi_horizon.csv", stringsAsFactors = FALSE)
mh <- mh[mh$calibration == "NormCQR", ]
base_is <- mh[mh$model == "B3_LinearQR_Daily", c("horizon", "interval_score")]
names(base_is)[2] <- "base_is"
mh <- merge(mh, base_is, by = "horizon")
mh$reduction <- (mh$base_is - mh$interval_score) / mh$base_is * 100
mod_map <- c("B4_HAR_QR" = "B4 HAR", "B5_LinearQR_Full" = "B5 全特征",
             "M3_LGBM_MultiFreq" = "M3 多频树", "M4_Hybrid_HAR_LGBM" = "M4 混合")
sel <- mh[mh$model %in% names(mod_map), ]
sel$model_label <- factor(mod_map[sel$model], levels = unname(mod_map))
sel$horizon_label <- factor(sel$horizon, levels = c(1, 5, 21), labels = c("1 日", "5 日", "21 日"))
p1 <- ggplot(sel, aes(horizon_label, reduction, colour = model_label, group = model_label)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#8A99AA", linewidth = 0.4) +
  geom_line(linewidth = 0.8) + geom_point(size = 2.2) +
  scale_colour_manual(values = c("B4 HAR" = unname(eff_cols["orange"]),
                                 "B5 全特征" = unname(eff_cols["blue"]),
                                 "M3 多频树" = unname(eff_cols["rose"]),
                                 "M4 混合" = unname(eff_cols["teal"]))) +
  scale_y_continuous(limits = c(-1.6, 2.4), breaks = seq(-1.5, 2, 0.5)) +
  labs(title = "高频信息的期限衰减", subtitle = "相对 B3 日频模型的 IS 改进 (%)；负值表示劣于 B3",
       x = NULL, y = "IS 改进 (%)", colour = NULL) +
  base_theme + theme(legend.position = "top", legend.text = element_text(size = 8.2)) +
  guides(colour = guide_legend(nrow = 2))

a5 <- read.csv("route_a/outputs/exp1_h5_summary.csv", stringsAsFactors = FALSE)
a5 <- a5[a5$calibration == "NormCQR", ]
mcs <- read.csv("route_a/outputs/exp1_h5_mcs.csv", stringsAsFactors = FALSE)
mcs <- mcs[mcs$calibration == "NormCQR", c("model", "mcs_pvalue", "in_mcs_90", "rank")]
a5 <- merge(a5, mcs, by = "model", all.x = TRUE)
a5$in_mcs_90 <- tolower(as.character(a5$in_mcs_90)) == "true"
mod_map2 <- c(
  "B0_Uncond" = "B0 无条件", "B1_EWMA_t" = "B1 EWMA-t", "B2_HAR_RV_t" = "B2 HAR-RV-t",
  "B3_LinearQR_Daily" = "B3 日频 QR", "B4_HAR_QR" = "B4 HAR QR",
  "B5_LinearQR_Full" = "B5 全特征 QR", "M1_LGBM_DailyVol" = "M1 LGBM 日频",
  "M2_LGBM_DailyFull" = "M2 LGBM 日频全", "M3_LGBM_MultiFreq" = "M3 LGBM 多频",
  "M4_Hybrid_HAR_LGBM" = "M4 混合"
)
a5$model_label <- factor(mod_map2[a5$model], levels = rev(mod_map2))
a5$mcs_flag <- factor(ifelse(a5$in_mcs_90, "进入 90% MCS", "未进入 90% MCS"),
                      levels = c("进入 90% MCS", "未进入 90% MCS"))
p2 <- ggplot(a5, aes(interval_score, model_label, colour = mcs_flag)) +
  geom_segment(aes(x = 0.168, xend = interval_score, y = model_label, yend = model_label),
               colour = "#D5DEE7", linewidth = 0.7) +
  geom_point(size = 3.0) +
  geom_text(aes(label = sprintf("%.4f", interval_score)), hjust = -0.22,
            size = 2.8, colour = "#354D65", show.legend = FALSE) +
  scale_colour_manual(values = c("进入 90% MCS" = unname(eff_cols["blue"]),
                                 "未进入 90% MCS" = "#9FB0C0")) +
  scale_x_continuous(limits = c(0.168, 0.198), breaks = seq(0.170, 0.195, 0.005),
                     expand = expansion(mult = c(0, 0.01))) +
  labs(title = "5 日终点 IS 与 MCS", subtitle = "NormCQR；越短越好",
       x = "平均区间得分 (IS)", y = NULL, colour = NULL) +
  base_theme + theme(legend.position = "top", legend.text = element_text(size = 8.2),
                     axis.text.y = element_text(size = 8.5))
panel_pair(p1, p2, file.path(OUT, "fig1_horizon_models.pdf"),
           width = 11.0, height = 4.7, widths = c(0.95, 1.08))

# ---------------------------------------------------------------------------
# Figure 4: path safety frontier and conditional path coverage
# ---------------------------------------------------------------------------
ps <- read.csv("route_c/outputs/exp2_path_summary.csv", stringsAsFactors = FALSE)
ps$model_lab <- ifelse(ps$model == "B5_Base", "B5 基准",
                       ifelse(ps$model == "B5_Filing", "B5+财报", "M4+财报"))
ps$track_lab <- ifelse(ps$calibration %in% c("Terminal_NormCQR"), "终点",
                       ifelse(ps$calibration == "ABM_Reflection", "ABM",
                              ifelse(grepl("Event_Mondrian", ps$calibration), "Event",
                                     "Pooled")))
sel_tracks <- c("Terminal_NormCQR", "ABM_Reflection", "Pooled_Path_NormSup",
                "Event_Mondrian_Path_Sup", "Event_Mondrian_Path_EWSup")
sel_models <- c("B5_Base", "B5_Filing", "M4_Filing")
sc <- ps[ps$model %in% sel_models & ps$calibration %in% sel_tracks, ]
sc$model_lab <- factor(sc$model_lab, levels = c("B5 基准", "B5+财报", "M4+财报"))
sc$track_lab <- factor(sc$track_lab, levels = c("终点", "ABM", "Pooled", "Event"))
p1 <- ggplot(sc, aes(width_ratio_vs_b5_term, path_cov * 100, colour = model_lab, shape = track_lab)) +
  geom_hline(yintercept = 90, linetype = "dashed", colour = "#505F76", linewidth = 0.45) +
  geom_vline(xintercept = 1, linetype = "dotted", colour = "#8A99AA", linewidth = 0.4) +
  geom_point(size = 2.8, alpha = 0.92) +
  scale_colour_manual(values = c("B5 基准" = unname(eff_cols["blue"]),
                                 "B5+财报" = unname(eff_cols["teal"]),
                                 "M4+财报" = unname(eff_cols["orange"]))) +
  scale_shape_manual(values = c("终点" = 16, "ABM" = 17,
                                "Pooled" = 15, "Event" = 18)) +
  scale_x_continuous(limits = c(0.98, 1.30), breaks = seq(1.0, 1.3, 0.05)) +
  scale_y_continuous(limits = c(79.5, 91.5), breaks = seq(80, 90, 2)) +
  labs(title = "路径安全与宽度前沿", subtitle = "相对 B5 终点区间的宽度比；虚线为 90% 目标",
       x = "宽度比", y = "路径安全率 (%)", colour = NULL, shape = NULL) +
  base_theme + theme(legend.position = "bottom", legend.box = "vertical",
                     legend.text = element_text(size = 7.8)) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

get_pc <- function(model, cal) {
  r <- ps[ps$model == model & ps$calibration == cal, ]
  c(r$post_path_cov * 100, r$quiet_path_cov * 100, r$due_path_cov * 100)
}
tracks <- c("B5 终点区间", "B5 Event 路径", "M4+财报 Pooled 路径", "M4+财报 Event 路径")
covp <- rbind(
  data.frame(regime = regs, track = tracks[1], value = get_pc("B5_Base", "Terminal_NormCQR")),
  data.frame(regime = regs, track = tracks[2], value = get_pc("B5_Base", "Event_Mondrian_Path_Sup")),
  data.frame(regime = regs, track = tracks[3], value = get_pc("M4_Filing", "Pooled_Path_NormSup")),
  data.frame(regime = regs, track = tracks[4], value = get_pc("M4_Filing", "Event_Mondrian_Path_Sup"))
)
covp$regime <- factor(covp$regime, levels = regs)
covp$track <- factor(covp$track, levels = tracks)
p2 <- ggplot(covp, aes(regime, value, fill = track)) +
  geom_hline(yintercept = 90, linetype = "dashed", colour = "#505F76", linewidth = 0.45) +
  geom_col(position = position_dodge(width = 0.78), width = 0.68) +
  geom_text(aes(label = sprintf("%.1f", value)),
            position = position_dodge(width = 0.78), vjust = -0.35,
            size = 2.35, colour = "#354D65") +
  scale_fill_manual(values = c("B5 终点区间" = unname(eff_cols["slate"]),
                               "B5 Event 路径" = unname(eff_cols["orange"]),
                               "M4+财报 Pooled 路径" = unname(eff_cols["blue"]),
                               "M4+财报 Event 路径" = unname(eff_cols["teal"]))) +
  scale_y_continuous(breaks = seq(70, 95, 5),
                     expand = expansion(mult = c(0, 0.02))) +
  coord_cartesian(ylim = c(65, 98)) +
  labs(title = "分状态路径安全率", subtitle = "虚线为 90% 目标",
       x = NULL, y = "路径安全率 (%)", fill = NULL) +
  base_theme + theme(legend.position = "top", legend.text = element_text(size = 7.2)) +
  guides(fill = guide_legend(nrow = 2))
panel_pair(p1, p2, file.path(OUT, "fig4_path_frontier.pdf"),
           width = 11.0, height = 4.8, widths = c(1.05, 1.05))

# ---------------------------------------------------------------------------
# Figure 5: competing-risks hazard ratios (robust block bootstrap CI)
# ---------------------------------------------------------------------------
cox <- read.csv("route_b/outputs/phase3_cox_competing_risks.csv", stringsAsFactors = FALSE, check.names = FALSE)
names(cox)[names(cox) == "exp(coef)"] <- "hr"
cov_map <- c(
  "aci_width" = "区间宽度", "interval_skew_asym" = "区间偏度",
  "dvol_22d" = "日频波动", "mom_21d" = "21 日动量",
  "downside_dvol_22d" = "下行半波动", "mkt_dvol_5d" = "市场短期波动",
  "har_tot_w" = "高频周波动", "jump_ratio_w" = "跳跃比",
  "rs_asym_w" = "半方差偏度", "ov_share_w" = "隔夜方差占比",
  "rv_ratio_dw" = "短长波动比", "rskew_w" = "已实现偏度",
  "mkt_rv_w" = "市场已实现波动"
)
cox <- cox[cox$covariate %in% names(cov_map), ]
cox$cov_label <- factor(cov_map[cox$covariate], levels = rev(unname(cov_map)))
cox$cause_label <- factor(cox$cause, levels = c("Lower_First", "Upper_First"),
                          labels = c("先下破", "先上破"))
p5 <- ggplot(cox, aes(hr, cov_label, colour = cause_label)) +
  geom_vline(xintercept = 1, linetype = "dashed", colour = "#505F76", linewidth = 0.45) +
  geom_errorbar(aes(xmin = hr_boot_lo95, xmax = hr_boot_hi95), width = 0.16,
                position = position_dodge(width = 0.42), linewidth = 0.55) +
  geom_point(position = position_dodge(width = 0.42), size = 2.0) +
  scale_colour_manual(values = c("先下破" = unname(eff_cols["blue"]),
                                 "先上破" = unname(eff_cols["orange"]))) +
  scale_x_continuous(limits = c(0.73, 1.18), breaks = seq(0.75, 1.15, 0.05)) +
  labs(title = "竞争风险模型的稳健风险比", subtitle = "点估计与交易日区块自助 95% 置信区间（L=10）；几何变量含机械成分",
       x = "风险比（HR，+1 标准差）", y = NULL, colour = NULL) +
  base_theme + theme(legend.position = "top", legend.text = element_text(size = 8.4),
                     axis.text.y = element_text(size = 8.8))
grDevices::cairo_pdf(file.path(OUT, "fig5_competing_risk_hr.pdf"),
                     width = 8.2, height = 5.2, family = "Hiragino Sans GB")
grid::grid.draw(ggplotGrob(p5))
grDevices::dev.off()

cat("Figures written to", OUT, "\n")
