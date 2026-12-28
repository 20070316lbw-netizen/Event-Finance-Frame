# Generate 9 publication-grade English figures (PNG 300 dpi + vector PDF)
# Run from project root: Rscript papers/0001/src/plot_figures.R

old_theme <- source("R/plot_style.R")$value
library(scales)
library(grid)

theme_set(theme_eff(base_family = "Helvetica"))

tbl_dir <- "papers/0001/tables"
fig_dir <- "papers/0001/figures"
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

save_fig <- function(plot_obj, stem, width = 10.6, height = 5.4) {
  png_path <- file.path(fig_dir, paste0(stem, ".png"))
  pdf_path <- file.path(fig_dir, paste0(stem, ".pdf"))
  ggsave(png_path, plot = plot_obj, width = width, height = height, dpi = 300, bg = "white")
  ggsave(pdf_path, plot = plot_obj, width = width, height = height, device = cairo_pdf, bg = "white")
}

save_hdual <- function(p_left, p_right, stem, width = 11.8, height = 5.4, widths = c(1.0, 1.0)) {
  draw_both <- function() {
    grid.newpage()
    pushViewport(viewport(layout = grid.layout(1, 2, widths = unit(widths, "null"))))
    print(p_left, vp = viewport(layout.pos.row = 1, layout.pos.col = 1))
    print(p_right, vp = viewport(layout.pos.row = 1, layout.pos.col = 2))
  }
  png_path <- file.path(fig_dir, paste0(stem, ".png"))
  pdf_path <- file.path(fig_dir, paste0(stem, ".pdf"))
  png(png_path, width = width, height = height, units = "in", res = 300, bg = "white", type = "cairo")
  draw_both()
  dev.off()
  cairo_pdf(pdf_path, width = width, height = height, bg = "white")
  draw_both()
  dev.off()
}

# ==============================================================================
# Figure 1: Multi-Horizon Information Decay & 5-Day Terminal MCS Comparison
# ==============================================================================
mh <- read.csv(file.path(tbl_dir, "exp1_horizon_dm.csv"), stringsAsFactors = FALSE)
pairs <- c("DailyMarketHF vs Daily","Base vs DailyMarketHF","Base vs Daily","DailyClock vs Daily","Filing vs Base")
mh_sub <- mh[mh$comparison %in% pairs, ]
mh_sub$model_f <- factor(mh_sub$comparison, levels=pairs,
    labels=c("Market HF","Stock HF","All HF","Clock | Daily","Filing | Base"))
mh_sub$h_f <- factor(paste0("H = ", mh_sub$horizon, "d"), levels = c("H = 1d", "H = 5d", "H = 10d", "H = 21d"))

p1_left <- ggplot(mh_sub, aes(x = h_f, y = gain_pct, fill = model_f)) +
  geom_hline(yintercept = 0, colour = "#505F76", linewidth = 0.5, linetype = "dashed") +
  geom_col(position = position_dodge(width = 0.78), width = 0.68, alpha = 0.90) +
  scale_fill_manual(values = unname(eff_cols[c("orange", "slate", "sky", "blue", "teal")])) +
  labs(
    title = "(A) Interval Score Gains Within Linear QR",
    subtitle = "Positive values indicate lower scores relative to each nested baseline",
    x = "Forecast Horizon", y = "IS Reduction (%)", fill = NULL
  ) +
  theme_eff(grid = "y", base_size = 10, base_family = "Helvetica") +
  theme(legend.position = "top", legend.text = element_text(size = 8.0))

mcs_p <- read.csv(file.path(tbl_dir, "exp1_terminal_mcs_pooled.csv"), stringsAsFactors = FALSE)
mcs_p <- mcs_p[order(mcs_p$daily_mean_loss, decreasing = TRUE), ]
mcs_p$cand_f <- factor(mcs_p$candidate, levels = mcs_p$candidate)
mcs_p$mcs_grp <- ifelse(mcs_p$in_90, "In 90% MCS", "Outside 90% MCS")

p1_right <- ggplot(mcs_p, aes(x = cand_f, y = daily_mean_loss, fill = mcs_grp)) +
  geom_col(width = 0.68, alpha = 0.90) +
  geom_text(aes(label = sprintf("%.4f (p=%.2f)", daily_mean_loss, p_mcs)), hjust = -0.05, size = 2.6, colour = "#192F49") +
  coord_flip(ylim = c(0, max(mcs_p$daily_mean_loss) * 1.24)) +
  scale_fill_manual(values = c("In 90% MCS" = unname(eff_cols["teal"]), "Outside 90% MCS" = "#A6B3C2")) +
  labs(
    title = "(B) 5-Day Terminal Interval Score & 90% MCS",
    subtitle = "Daily-equal-weighted loss under Pooled NormCQR (block bootstrap, B = 1,000)",
    x = NULL, y = "Daily Mean Interval Score (Lower is Better)", fill = NULL,
    caption = "Source: exp1_horizon_dm.csv & exp1_terminal_mcs_pooled.csv"
  ) +
  theme_eff(grid = "x", base_size = 10, base_family = "Helvetica") +
  theme(legend.position = "top", axis.text.y = element_text(size = 8.5))

save_hdual(p1_left, p1_right, "fig01_horizon_models", width = 12.2, height = 5.5, widths = c(1.0, 1.05))

# ==============================================================================
# Figure 2: Terminal-Path Gap (First-Breach Timing & Integer-Day KM vs. ABM)
# ==============================================================================
bt <- read.csv(file.path(tbl_dir, "exp3_breach_timing.csv"), stringsAsFactors = FALSE)
bt_all <- bt[bt$spec == "M3_Base_Pooled_NormCQR" & bt$regime == "All", ]
day_df <- rbind(
  data.frame(day = paste0("Day ", 1:5), session = "Overnight Gap", val = as.numeric(bt_all[1, paste0("day", 1:5, "_overnight")]) * 100),
  data.frame(day = paste0("Day ", 1:5), session = "Intraday (5m)", val = as.numeric(bt_all[1, paste0("day", 1:5, "_intraday")]) * 100)
)
day_df$day_f <- factor(day_df$day, levels = paste0("Day ", 1:5))
day_df$session_f <- factor(day_df$session, levels = c("Intraday (5m)", "Overnight Gap"))

p2_left <- ggplot(day_df, aes(x = day_f, y = val, fill = session_f)) +
  geom_col(width = 0.62, alpha = 0.92) +
  scale_fill_manual(values = c("Intraday (5m)" = unname(eff_cols["blue"]), "Overnight Gap" = unname(eff_cols["orange"]))) +
  labs(
    title = "(A) Holding-Day First-Breach Timing (M3_Base Terminal)",
    subtitle = sprintf("Total path breach = %.2f%% | Overnight share = %.1f%% of first breaches",
                       bt_all$total_breach_rate * 100, bt_all$overnight_share_of_breaches * 100),
    x = "Holding Day", y = "First-Breach Incidence (%)", fill = NULL
  ) +
  theme_eff(grid = "y", base_size = 10, base_family = "Helvetica") +
  theme(legend.position = "top")

km <- read.csv(file.path(tbl_dir, "exp3_km_vs_abm.csv"), stringsAsFactors = FALSE)
km_all <- km[km$regime == "All", ]
km_long <- rbind(
  data.frame(day = km_all$day, curve = "Empirical KM (5m Close)", surv = km_all$km_survival * 100),
  data.frame(day = km_all$day, curve = "ABM (Implied Vol, Zero Drift)", surv = km_all$abm_implied_zero_drift * 100),
  data.frame(day = km_all$day, curve = "ABM (Realized 5d Vol)", surv = km_all$abm_realized_vol * 100)
)
km_long$curve_f <- factor(km_long$curve, levels = c("Empirical KM (5m Close)", "ABM (Implied Vol, Zero Drift)", "ABM (Realized 5d Vol)"))

p2_right <- ggplot(km_long, aes(x = day, y = surv, colour = curve_f, linetype = curve_f)) +
  geom_hline(yintercept = 90.0, colour = unname(eff_cols["rose"]), linewidth = 0.6, linetype = "dashed") +
  geom_line(linewidth = 1.0) +
  geom_point(size = 2.4) +
  annotate("text", x = 1.05, y = 88.6, label = "90% Nominal Terminal Coverage", colour = unname(eff_cols["rose"]), size = 3.0, hjust = 0) +
  scale_x_continuous(breaks = 1:5, labels = paste0("t = ", 1:5, "d")) +
  scale_y_continuous(limits = c(74, 100.5)) +
  scale_colour_manual(values = unname(eff_cols[c("teal", "slate", "purple")])) +
  scale_linetype_manual(values = c("solid", "dashed", "dotdash")) +
  labs(
    title = "(B) Integer-Day Double-Barrier Survival: Empirical vs. ABM",
    subtitle = "Early overnight jump drag followed by late diffusion catch-up",
    x = "Holding Day", y = "Path Survival Rate (%)", colour = NULL, linetype = NULL,
    caption = "Source: exp3_breach_timing.csv & exp3_km_vs_abm.csv (n = 378,509 paths)"
  ) +
  theme_eff(grid = "both", base_size = 10, base_family = "Helvetica") +
  theme(legend.position = "top", legend.text = element_text(size = 8.2))

save_hdual(p2_left, p2_right, "fig02_terminal_path_gap", width = 12.0, height = 5.4, widths = c(1.0, 1.05))

# ==============================================================================
# Figure 3: Filing-Cycle Risk Amplification & Pooled vs. Event-Mondrian Coverage
# ==============================================================================
rd <- read.csv(file.path(tbl_dir, "regime_descriptives.csv"), stringsAsFactors = FALSE)
bt_f3 <- read.csv(file.path(tbl_dir, "exp3_breach_timing.csv"), stringsAsFactors = FALSE)
bt_f3 <- bt_f3[bt_f3$spec == "M3_Base_Pooled_NormCQR" & bt_f3$regime != "All", c("regime", "mean_fwd5d_ov_var_share")]
rd_sub <- rd[rd$regime != "All", ]
rd_sub <- merge(rd_sub, bt_f3, by = "regime", all.x = TRUE, sort = FALSE)
rd_sub$reg_f <- factor(rd_sub$regime, levels = c("Post_Filing", "Quiet", "Event_Due"))
rd_sub <- rd_sub[order(rd_sub$reg_f), ]
risk_long <- rbind(
  data.frame(regime = rd_sub$reg_f, metric = "5d Return Std Dev", val = rd_sub$sd_y5d * 100),
  data.frame(regime = rd_sub$reg_f, metric = "Mean 5m Path Range", val = rd_sub$mean_path_range * 100),
  data.frame(regime = rd_sub$reg_f, metric = "Fwd 5d Ovn Var Share", val = rd_sub$mean_fwd5d_ov_var_share * 100)
)
risk_long$metric_f <- factor(risk_long$metric, levels = c("5d Return Std Dev", "Mean 5m Path Range", "Fwd 5d Ovn Var Share"))

due_share_pct <- rd_sub$share[rd_sub$regime == "Event_Due"] * 100
vol_ratio_due <- rd_sub$sd_y5d[rd_sub$regime == "Event_Due"] / rd_sub$sd_y5d[rd_sub$regime == "Quiet"]

p3_left <- ggplot(risk_long, aes(x = regime, y = val, fill = regime)) +
  geom_col(width = 0.62, alpha = 0.90) +
  geom_text(aes(label = sprintf("%.2f%%", val)), vjust = -0.35, size = 2.8, colour = "#192F49") +
  facet_wrap(~ metric_f, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = unname(eff_cols[c("blue", "teal", "orange")])) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.16))) +
  guides(fill = "none") +
  labs(
    title = "(A) Forward 5d Risk Profile Across Filing Regimes",
    subtitle = sprintf("Event_Due comprises %.2f%% of evaluation obs with ~%.2fx return volatility vs. Quiet",
                       due_share_pct, vol_ratio_due),
    x = NULL, y = "Percentage (%)"
  ) +
  theme_eff(grid = "y", base_size = 9.5, base_family = "Helvetica") +
  theme(axis.text.x = element_text(angle = 15, hjust = 0.5, size = 8.0))

ts <- read.csv(file.path(tbl_dir, "exp1_terminal_summary.csv"), stringsAsFactors = FALSE)
ps <- read.csv(file.path(tbl_dir, "exp2_path_summary.csv"), stringsAsFactors = FALSE)
b5t <- ts[ts$model == "B5_Base" & ts$calibrator %in% c("Pooled_NormCQR", "EM_NormCQR"), ]
b5p <- ps[ps$model == "B5_Base" & ps$calibrator %in% c("Pooled_PS_Sym", "EM_PS_Sym"), ]
cov_rows <- rbind(
  data.frame(target = "Terminal Target", cal = ifelse(b5t$calibrator == "Pooled_NormCQR", "Pooled", "Event-Mondrian"), reg = "Post_Filing", val = b5t$post_cov * 100),
  data.frame(target = "Terminal Target", cal = ifelse(b5t$calibrator == "Pooled_NormCQR", "Pooled", "Event-Mondrian"), reg = "Quiet", val = b5t$quiet_cov * 100),
  data.frame(target = "Terminal Target", cal = ifelse(b5t$calibrator == "Pooled_NormCQR", "Pooled", "Event-Mondrian"), reg = "Event_Due", val = b5t$due_cov * 100),
  data.frame(target = "Path-Safety Target", cal = ifelse(b5p$calibrator == "Pooled_PS_Sym", "Pooled", "Event-Mondrian"), reg = "Post_Filing", val = b5p$post_path_cov * 100),
  data.frame(target = "Path-Safety Target", cal = ifelse(b5p$calibrator == "Pooled_PS_Sym", "Pooled", "Event-Mondrian"), reg = "Quiet", val = b5p$quiet_path_cov * 100),
  data.frame(target = "Path-Safety Target", cal = ifelse(b5p$calibrator == "Pooled_PS_Sym", "Pooled", "Event-Mondrian"), reg = "Event_Due", val = b5p$due_path_cov * 100)
)
cov_rows$reg_f <- factor(cov_rows$reg, levels = c("Post_Filing", "Quiet", "Event_Due"))
cov_rows$cal_f <- factor(cov_rows$cal, levels = c("Pooled", "Event-Mondrian"))
cov_rows$tgt_f <- factor(cov_rows$target, levels = c("Terminal Target", "Path-Safety Target"))

term_qd_pp <- b5t$quiet_minus_due[b5t$calibrator == "Pooled_NormCQR"] * 100
path_qd_pp <- b5p$quiet_minus_due_path[b5p$calibrator == "Pooled_PS_Sym"] * 100

p3_right <- ggplot(cov_rows, aes(x = reg_f, y = val, fill = cal_f)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.66, alpha = 0.90) +
  geom_hline(yintercept = 90.0, linetype = "dashed", colour = unname(eff_cols["rose"]), linewidth = 0.65) +
  geom_text(aes(label = sprintf("%.1f%%", val)), position = position_dodge(width = 0.78), vjust = -0.38, size = 2.35, colour = "#192F49") +
  facet_wrap(~ tgt_f, ncol = 2) +
  scale_fill_manual(values = c("Pooled" = "#9AA8B8", "Event-Mondrian" = unname(eff_cols["teal"]))) +
  scale_y_continuous(limits = c(0, 104)) +
  labs(
    title = "(B) Conditional Coverage Restoration (B5_Base: Pooled vs. EM)",
    subtitle = sprintf("Stratification eliminates %.1f to %.1f pp Quiet-vs.-Due gaps for both targets",
                       term_qd_pp, path_qd_pp),
    x = NULL, y = "Coverage / Path Safety (%)", fill = NULL,
    caption = "Source: regime_descriptives.csv, exp3_breach_timing.csv, exp1 & exp2 summaries"
  ) +
  theme_eff(grid = "y", base_size = 9.5, base_family = "Helvetica") +
  theme(legend.position = "top", axis.text.x = element_text(angle = 12, hjust = 0.5, size = 8.0))

save_hdual(p3_left, p3_right, "fig03_event_risk_coverage", width = 12.4, height = 5.3, widths = c(1.0, 1.05))

# ==============================================================================
# Figure 4: Path-Safety Width Frontier & Regime Safety Comparison
# ==============================================================================
ps_sub <- ps[ps$model %in% c("B5_Base", "B5_Filing", "M3_Base", "M3_Filing", "DP_Filing") &
             ps$calibrator %in% c("Terminal_NormCQR", "ABM_Reflection", "Pooled_PS_Sym", "Pooled_PS_Asym", "ACI_PS_Sym", "EM_PS_Sym", "EM_PS_Asym"), ]
ps_sub$mod_f <- factor(ps_sub$model, levels = c("B5_Base", "M3_Base", "B5_Filing", "M3_Filing", "DP_Filing"))

p4_left <- ggplot(ps_sub, aes(x = width_ratio, y = path_cov * 100, colour = mod_f, shape = calibrator)) +
  geom_hline(yintercept = 90.0, linetype = "dashed", colour = unname(eff_cols["rose"]), linewidth = 0.6) +
  geom_point(size = 3.1, alpha = 0.92) +
  scale_colour_manual(values = unname(eff_cols[c("slate", "sky", "blue", "teal", "purple")])) +
  scale_shape_manual(values = c(1, 4, 16, 17, 15, 18, 8)) +
  labs(
    title = "(A) Path Safety vs. Interval Width Ratio Frontier",
    subtitle = "Width ratio normalized by B5_Base Terminal_NormCQR mean width",
    x = "Mean Width Ratio (vs. B5_Base Terminal)", y = "Overall 5m Path Safety (%)",
    colour = "Model", shape = "Calibrator"
  ) +
  theme_eff(grid = "both", base_size = 9.5, base_family = "Helvetica") +
  theme(legend.position = "right", legend.text = element_text(size = 7.5), legend.title = element_text(size = 8.0))

rep_specs <- list(
  c("B5_Base", "Terminal_NormCQR", "B5_Base | Terminal"),
  c("B5_Base", "ABM_Reflection", "B5_Base | ABM Refl."),
  c("B5_Base", "Pooled_PS_Sym", "B5_Base | Pooled-PS"),
  c("M3_Filing", "Pooled_PS_Sym", "M3_Fil | Pooled-PS"),
  c("M3_Filing", "EM_PS_Sym", "M3_Fil | EM-PS Sym"),
  c("M3_Filing", "EM_PS_Asym", "M3_Fil | EM-PS Asym")
)
rep_rows <- do.call(rbind, lapply(rep_specs, function(sp) {
  r <- ps[ps$model == sp[1] & ps$calibrator == sp[2], ]
  rbind(
    data.frame(spec = sp[3], regime = "Post_Filing", safety = r$post_path_cov * 100),
    data.frame(spec = sp[3], regime = "Quiet", safety = r$quiet_path_cov * 100),
    data.frame(spec = sp[3], regime = "Event_Due", safety = r$due_path_cov * 100)
  )
}))
rep_rows$spec_f <- factor(rep_rows$spec, levels = sapply(rep_specs, `[`, 3))
rep_rows$reg_f <- factor(rep_rows$regime, levels = c("Post_Filing", "Quiet", "Event_Due"))

p4_right <- ggplot(rep_rows, aes(x = reg_f, y = safety, fill = spec_f)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.70, alpha = 0.90) +
  geom_hline(yintercept = 90.0, linetype = "dashed", colour = unname(eff_cols["rose"]), linewidth = 0.6) +
  scale_fill_manual(values = unname(eff_cols[c("slate", "orange", "sky", "blue", "teal", "purple")])) +
  scale_y_continuous(limits = c(0, 102)) +
  labs(
    title = "(B) Regime-Specific Path Safety Across Calibrators",
    subtitle = "Only Event-Mondrian Path-Supremum restores ~90% Event_Due path safety",
    x = NULL, y = "5m Path Safety (%)", fill = NULL,
    caption = "Source: exp2_path_summary.csv (alpha = 0.10)"
  ) +
  theme_eff(grid = "y", base_size = 9.5, base_family = "Helvetica") +
  theme(legend.position = "top", legend.text = element_text(size = 7.5))

save_hdual(p4_left, p4_right, "fig04_path_frontier", width = 12.6, height = 5.4, widths = c(1.08, 1.0))

# ==============================================================================
# Figure 5: Dynamic Monthly OOS Path Coverage (2023-07 to 2026-10)
# ==============================================================================
mo <- read.csv(file.path(tbl_dir, "exp2_monthly_path_cov.csv"), stringsAsFactors = FALSE)
mo$month <- as.Date(substr(mo$month, 1, 10))
mo_sub <- mo[mo$model == "M3_Filing" & mo$calibrator %in% c("Terminal_NormCQR", "ABM_Reflection", "Pooled_PS_Sym", "ACI_PS_Sym", "EM_PS_Sym"), ]
mo_sub$cal_f <- factor(
  mo_sub$calibrator,
  levels = c("Terminal_NormCQR", "ABM_Reflection", "Pooled_PS_Sym", "ACI_PS_Sym", "EM_PS_Sym")
)

p5 <- ggplot(mo_sub, aes(x = month, y = path_cov * 100, colour = cal_f)) +
  geom_hline(yintercept = 90.0, linetype = "dashed", colour = unname(eff_cols["rose"]), linewidth = 0.7) +
  geom_line(linewidth = 0.85, alpha = 0.90) +
  geom_point(size = 1.6) +
  scale_x_date(date_breaks = "4 months", date_labels = "%Y-%m") +
  scale_y_continuous(limits = c(68, 98)) +
  scale_colour_manual(values = unname(eff_cols[c("slate", "orange", "sky", "purple", "teal")])) +
  labs(
    title = "Out-of-Sample Monthly Path Safety Trajectory (M3_Filing, 2023-07 to 2026-10)",
    subtitle = "Monthly cross-sectional 5m path coverage; dashed line marks nominal 90% target",
    x = NULL, y = "Monthly Path Safety (%)", colour = "Calibrator",
    caption = "Source: exp2_monthly_path_cov.csv (40 evaluation months, 816 trading days)"
  ) +
  theme_eff(grid = "both", base_size = 10.5, base_family = "Helvetica") +
  theme(legend.position = "top")

save_fig(p5, "fig05_dynamic_coverage", width = 10.8, height = 5.0)

# ==============================================================================
# Figure 6: Cause-Specific Competing-Risk Hazard Ratios (Block Bootstrap 95% CI)
# ==============================================================================
hr <- read.csv(file.path(tbl_dir, "exp3_competing_risk_hr.csv"), stringsAsFactors = FALSE)
cov_order <- rev(unique(hr$covariate))
hr$cov_f <- factor(hr$covariate, levels = cov_order)
hr$evt_f <- factor(hr$event, levels = c("Lower_First", "Upper_First"), labels = c("Lower-First Breach", "Upper-First Breach"))

p6 <- ggplot(hr, aes(x = cov_f, y = hr, colour = evt_f)) +
  geom_hline(yintercept = 1.0, linetype = "dashed", colour = "#505F76", linewidth = 0.55) +
  geom_errorbar(aes(ymin = hr_ci_low, ymax = hr_ci_high), position = position_dodge(width = 0.60), width = 0.28, linewidth = 0.7) +
  geom_point(position = position_dodge(width = 0.60), size = 2.4) +
  coord_flip() +
  scale_colour_manual(values = c("Lower-First Breach" = unname(eff_cols["rose"]), "Upper-First Breach" = unname(eff_cols["teal"]))) +
  labs(
    title = "Competing-Risk Cox PH Standardized Hazard Ratios (95% 10-Day Block Bootstrap CIs)",
    subtitle = "Strict training sample (label_end < 2025-04-08); geometry terms include mechanical boundary proximity",
    x = NULL, y = "Standardized Hazard Ratio (+1 SD)", colour = "First-Passage Event",
    caption = "Source: exp3_competing_risk_hr.csv (B = 100 circular block bootstrap replicates, L = 10 trading days)"
  ) +
  theme_eff(grid = "x", base_size = 10.0, base_family = "Helvetica") +
  theme(legend.position = "top")

save_fig(p6, "fig06_competing_risk_hr", width = 10.2, height = 6.2)

# ==============================================================================
# Figure 7: Eight-Family Placebo Battery & 2018-2021 Historical Validation
# ==============================================================================
pl_sum <- read.csv(file.path(tbl_dir, "exp4_placebo_summary.csv"), stringsAsFactors = FALSE)
pl_cal <- pl_sum[pl_sum$metric == "Path_IS" & grepl("^Cal_", pl_sum$family), ]
pl_mod <- pl_sum[pl_sum$metric == "Path_IS" & grepl("^Model_", pl_sum$family) & !grepl("M2_Filing|M3_Filing", pl_sum$family), ]
pl_sub <- rbind(pl_cal, pl_mod)
pl_sub$fam_f <- factor(pl_sub$family, levels = rev(pl_sub$family))

p7_left <- ggplot(pl_sub, aes(x = fam_f)) +
  geom_hline(yintercept = 0, linetype = "dotted", colour = "#8A99A8") +
  geom_linerange(aes(ymin = placebo_min * 1000, ymax = placebo_max * 1000), colour = "#7A8A9A", linewidth = 1.6, alpha = 0.6) +
  geom_point(aes(y = placebo_mean * 1000, shape = "Placebo Mean (Range)"), colour = unname(eff_cols["slate"]), size = 3.0) +
  geom_point(aes(y = real_diff * 1000, shape = "Real SEC Filing Calendar"), colour = unname(eff_cols["rose"]), size = 3.4) +
  coord_flip() +
  scale_shape_manual(values = c("Real SEC Filing Calendar" = 17, "Placebo Mean (Range)" = 16)) +
  labs(
    title = "(A) Eight-Family Placebo Diagnostics (PathIS x 10^3)",
    subtitle = "Lower scores indicate more accurate bands. Ranges span individual runs.",
    x = NULL, y = "Delta PathIS x 10^3 (Lower = Larger Gain)", shape = NULL
  ) +
  theme_eff(grid = "x", base_size = 9.5, base_family = "Helvetica") +
  theme(legend.position = "top", axis.text.y = element_text(size = 8.2))

hs <- read.csv(file.path(tbl_dir, "exp4_historical_2014_2021.csv"), stringsAsFactors = FALSE)
hs_sub <- hs[hs$model == "Daily_FullFiling", ]
hs_sub$sl_f <- factor(
  hs_sub$slice,
  levels = c("All_2018_2021", "Due_2018_2021", "Year_2018", "Year_2019", "Year_2020", "Year_2021"),
  labels = c("All 2018-21", "Event_Due 2018-21", "2018", "2019", "2020", "2021")
)

p7_right <- ggplot(hs_sub, aes(x = sl_f, y = daily_diff_vs_base * 1000)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#505F76", linewidth = 0.6) +
  geom_errorbar(aes(ymin = ci_low * 1000, ymax = ci_high * 1000), width = 0.25, linewidth = 0.8, colour = unname(eff_cols["teal"])) +
  geom_point(size = 3.0, colour = unname(eff_cols["teal"])) +
  labs(
    title = "(B) Historical OOS Validation (2018-2021 Daily PathIS Diff)",
    subtitle = "Trained 2014-2017 (SEC companyfacts); 95% NW-HAC CIs (Due, 2018/19/21 < 0; 2020 spans 0)",
    x = NULL, y = "Daily Mean PathIS Diff vs. Daily_Base (x 10^3)",
    caption = "Source: exp4_placebo_summary.csv & exp4_historical_2014_2021.csv"
  ) +
  theme_eff(grid = "y", base_size = 9.5, base_family = "Helvetica") +
  theme(axis.text.x = element_text(angle = 12, hjust = 0.5, size = 8.2))

save_hdual(p7_left, p7_right, "fig07_placebo_and_history", width = 12.4, height = 5.2, widths = c(1.08, 1.0))

# ==============================================================================
# Figure 8: Economic Value (10% Vol-Targeting & Intra-Horizon Stop Overlay)
# ==============================================================================
vt <- read.csv(file.path(tbl_dir, "exp5_vol_target_backtest.csv"), stringsAsFactors = FALSE)
vt10 <- vt[vt$strategy == "vt10" & vt$cost_bps_oneway == 10.0, ]
vt10$mod_f <- factor(vt10$model, levels = vt10$model)

p8_left <- ggplot(vt10, aes(x = mod_f, y = realized_ann_vol * 100, fill = mod_f)) +
  geom_col(width = 0.62, alpha = 0.92) +
  geom_hline(yintercept = 10.0, linetype = "dashed", colour = unname(eff_cols["rose"]), linewidth = 0.75) +
  geom_text(aes(label = sprintf("%.2f%%\nSR %.2f", realized_ann_vol * 100, net_sharpe)), vjust = 1.35, size = 2.55, lineheight = 0.92, fontface = "bold", colour = "white") +
  scale_fill_manual(values = unname(eff_cols[c("slate", "sky", "blue", "purple", "teal", "orange")])) +
  scale_y_continuous(limits = c(0, 11.4)) +
  guides(fill = "none") +
  labs(
    title = "(A) 10% Target-Volatility Realized Vol & Net Sharpe (10 bps)",
    subtitle = "5-phase non-overlapping rebalancing average (2023-07 to 2026-10)",
    x = NULL, y = "Realized Annualized Volatility (%)"
  ) +
  theme_eff(grid = "y", base_size = 9.5, base_family = "Helvetica") +
  theme(axis.text.x = element_text(angle = 18, hjust = 0.5, size = 8.0))

ov <- read.csv(file.path(tbl_dir, "exp5_path_risk_overlay.csv"), stringsAsFactors = FALSE)
ov$spec_f <- factor(ov$spec, levels = rev(ov$spec))
ov_long <- rbind(
  data.frame(spec_f = ov$spec_f, metric = "Stop-Out Rate (%)", val = ov$stop_out_rate * 100),
  data.frame(spec_f = ov$spec_f, metric = "Cond. Whipsaw (%)", val = ov$whipsaw_cond_rate * 100),
  data.frame(spec_f = ov$spec_f, metric = "Due / Quiet Ratio", val = ov$due_to_quiet_ratio)
)
ov_long$metric_f <- factor(ov_long$metric, levels = c("Stop-Out Rate (%)", "Cond. Whipsaw (%)", "Due / Quiet Ratio"))

p8_right <- ggplot(ov_long, aes(x = spec_f, y = val, fill = metric_f)) +
  geom_col(width = 0.65, alpha = 0.90) +
  geom_text(aes(label = sprintf("%.2f", val)), hjust = -0.1, size = 2.6, colour = "#192F49") +
  coord_flip() +
  facet_wrap(~ metric_f, scales = "free_x", ncol = 3) +
  scale_fill_manual(values = unname(eff_cols[c("blue", "orange", "teal")])) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.25))) +
  guides(fill = "none") +
  labs(
    title = "(B) Intra-Horizon Stop-Loss Overlay Diagnostics",
    subtitle = "Path-conformal and Event-Mondrian bands slash stop-outs and Event_Due concentration",
    x = NULL, y = "Metric Value",
    caption = "Source: exp5_vol_target_backtest.csv & exp5_path_risk_overlay.csv"
  ) +
  theme_eff(grid = "x", base_size = 9.5, base_family = "Helvetica") +
  theme(axis.text.y = element_text(size = 8.0))

save_hdual(p8_left, p8_right, "fig08_economic_value", width = 12.8, height = 5.4, widths = c(0.95, 1.2))

theme_set(old_theme)

# Matched-budget diagnostics. All comparison multipliers are retrospective.
risk <- read.csv(file.path(tbl_dir, "matched_risk.csv"))
keep <- risk[risk$model == "b5_base_term" |
             (risk$model == "m3_filing_em_asym" & risk$rule == "original"), ]
stopifnot(nrow(keep) == 5)
keep$key <- ifelse(keep$model == "m3_filing_em_asym", "filing", keep$rule)
keep$method <- factor(keep$key, levels = rev(c("original", "equal_width", "equal_stop_rate", "equal_ES5", "filing")),
                     labels = rev(c("B5 terminal", "B5 matched width", "B5 matched stop rate",
                                    "B5 matched ES", "M3 filing, asymmetric")))
dots <- rbind(transform(keep, state = "Quiet", value = 100 * quiet),
              transform(keep, state = "Filing due", value = 100 * due))
p9 <- ggplot(keep, aes(y = method)) +
  geom_segment(aes(x = quiet * 100, xend = due * 100, yend = method),
               linewidth = 1.5, colour = "#CED9E2") +
  geom_point(data = dots, aes(x = value, colour = state), size = 4.1) +
  geom_text(data = dots, aes(x = value, label = sprintf("%.2f%%", value), colour = state,
              hjust = ifelse(value == pmin(quiet, due) * 100, 1.35, -0.35)),
            size = 3.7, fontface = "bold") +
  scale_colour_manual(values = c("Quiet" = "#126D79", "Filing due" = "#B74224")) +
  scale_x_continuous(limits = c(1,16.5), breaks = seq(2,16,2), labels = function(x) paste0(x, "%")) +
  labs(title = "Filing-aware bands narrow the gap in stop rates across states",
       subtitle = "The three rescaled B5 rules each match one budget of the asymmetric M3 rule.",
       x = "Five-day lower-stop rate", y = NULL, colour = NULL,
       caption = "378,509 paths settled by 8 Oct 2026. Matching uses the evaluation sample. ES is the lower 5% tail mean.") +
  theme_eff(grid = "x", base_size = 12, base_family = "Helvetica") +
  theme(legend.position = "top")
save_fig(p9, "fig09_matched_stops", width = 11, height = 5.6)
cat("Saved 9 figures in PNG and PDF formats.
")
