# Main results figure (2x2):
#   (a) pretrained vs random encoder, all local data, S/M/L, with held-out region points;
#   (b) fine-tuned vs scratch by share of local data, S/M/L, with region points;
#   (c) fine-tuned vs scratch after post-2020 war onsets (rule-selected: UKR, MMR, ECU, IRN; ordered by mean gain), S/M/L by month;
#   (d) Brazil homicide, pretrained vs random encoder, S/M/L by share of local data.
# Usage (repo root): Rscript scripts/replication_v5/fig_results_main.R [data_dir] [out_dir]
#   data_dir default scripts/replication_v5 (fig_results_main_data.csv, fig_results_main_ft_SML.csv, fig_results_main_onset_SML.csv)
#   out_dir  default figures_tables/v5 -> fig_results_main.{png,pdf}
# Data are transcribed from the result files (see each data file's header and pipeline/README.md):
#   a: outputs/bootstrap_ci_{S,M,L}_fullsrc_block5_msfix(_rand) -> pretrained minus random, incidence, B_temporal
#   b: outputs/bootstrap_ft_fullsrc_{S,M,L}_full_block5.csv (as-run months_since; regenerate after the msfix FT rerun)
#   c: outputs/onset/onset_boot_post2020{,_S,_L}.csv (stage 11; block5 columns)
#   d: outputs/crossdomain/xd_{s,m}_boot.csv, C1 nested, rand_emb_base vs emb_base, rel_reduction x 100, ci_2way
# Panel letters in fig_results_main_data.csv `panel`: d->(a), c->(d) (historical labels; its a/b rows are superseded by the S/M/L files).
SHOW_REGIONS_B <- TRUE
library(ggplot2)
library(dplyr)
library(patchwork)

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[1] else "scripts/replication_v5"
out_dir  <- if (length(args) >= 2) args[2] else "figures_tables/v5"
f_main  <- file.path(data_dir, "fig_results_main_data.csv")
f_ft    <- file.path(data_dir, "fig_results_main_ft_SML.csv")
f_onset <- file.path(data_dir, "fig_results_main_onset_SML.csv")
stopifnot(file.exists(f_main), file.exists(f_ft), file.exists(f_onset))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
OUT_STEM <- file.path(out_dir, "fig_results_main")

d <- read.csv(f_main, stringsAsFactors = FALSE, comment.char = "#")
stopifnot(nrow(d) == 105, setequal(unique(d$panel), c("a", "b", "c", "d")))

reg_lab <- c(africa = "Africa", americas = "Americas", asia_pacific = "Asia-Pacific",
             europe = "Europe", mena = "MENA", south_asia = "South Asia")
dark2 <- RColorBrewer::brewer.pal(8, "Dark2")

base_theme <- theme_bw(base_size = 14) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        strip.background = element_rect(fill = "grey92"),
        strip.text = element_text(hjust = 0, size = 16),
        axis.text = element_text(size = 16, colour = "black"),
        axis.title = element_text(size = 16),
        legend.text = element_text(size = 15), legend.title = element_text(size = 15), legend.key.size = unit(1.4, "lines"),
        legend.position = "bottom")
zero <- geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50")

get_legend <- function(p) {
  g <- ggplotGrob(p)
  g$grobs[[which(sapply(g$grobs, function(x) x$name) == "guide-box")]]
}

# ================= Row 1: (a) and (b), shared y-axis ===========================
reg_cols   <- setNames(dark2[1:6], reg_lab)
reg_shapes <- setNames(c(16, 17, 15, 3, 8, 4), reg_lab)

row1 <- d %>% filter(panel %in% c("d", "a"))
y_lim <- range(c(row1$estimate, row1$lo95, row1$hi95), na.rm = TRUE)

region_panel <- function(p, xlevels, xlabels, strip) {
  dd <- d %>% filter(panel == p) %>%
    mutate(x_f = factor(x, levels = xlevels, labels = xlabels), strip = strip)
  pooled <- filter(dd, unit == "ALL")
  regs   <- filter(dd, unit != "ALL") %>%
    mutate(unit_lab = factor(reg_lab[unit], levels = reg_lab))
  ggplot() + zero +
    geom_point(data = regs, aes(x_f, estimate, colour = unit_lab, shape = unit_lab),
               size = 2.6, stroke = 0.9,
               position = position_jitter(width = 0.12, height = 0, seed = 123)) +
    geom_errorbar(data = pooled, aes(x_f, ymin = lo95, ymax = hi95), width = 0.15, linewidth = 1.2) +
    geom_point(data = pooled, aes(x_f, estimate), size = 3.2) +
    scale_colour_manual(values = reg_cols, limits = reg_lab, name = "Held-out\nregion") +
    scale_shape_manual(values = reg_shapes, limits = reg_lab, name = "Held-out\nregion") +

    guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2)) +
    facet_wrap(~strip) + labs(x = NULL, y = "\u0394 PR-AUC") + base_theme
}

p_a <- region_panel("d", c("S", "M", "L"),
                    c("Small\nencoder", "Medium\nencoder", "Large\nencoder"),
                    "(a) Pretrained vs. random encoder, all local data")
# ---- (b): S/M/L fine-tuned vs scratch by share (pooled; region points optional) ----
ft <- read.csv(f_ft, stringsAsFactors = FALSE, comment.char = "#")
shares <- c("0.25%", "0.5%", "0.75%", "1%", "2.5%", "5%", "10%")
size_lab <- c(S = "Small", M = "Medium", L = "Large")
size_off <- c(S = -0.25, M = 0, L = 0.25)
size_grey <- setNames(c("grey65", "grey40", "black"), size_lab)
size_shp  <- setNames(c(15, 17, 16), size_lab)
ft <- ft %>% mutate(xi = match(x, shares) + size_off[size],
                    size_f = factor(size_lab[size], levels = size_lab),
                    strip = "(b) Fine-tuned vs. scratch, by share of local data")
stopifnot(!any(is.na(ft$xi)), nrow(ft) == 147, sum(ft$unit == "ALL") == 21)
ft_pool <- filter(ft, unit == "ALL")
ft_reg  <- filter(ft, unit != "ALL") %>% mutate(unit_lab = factor(reg_lab[unit], levels = reg_lab))
p_b <- ggplot() + zero
if (SHOW_REGIONS_B) {
  p_b <- p_b + geom_point(data = ft_reg, aes(xi, estimate, colour = unit_lab, shape = unit_lab),
                          size = 1.5, stroke = 0.5, alpha = 0.45,
                          position = position_jitter(width = 0.05, height = 0, seed = 123)) +
    scale_colour_manual(values = reg_cols, limits = reg_lab, name = "Held-out\nregion") +
    scale_shape_manual(values = reg_shapes, limits = reg_lab, name = "Held-out\nregion")
}
pcol <- unname(size_grey[as.character(ft_pool$size_f)]); pshp <- unname(size_shp[as.character(ft_pool$size_f)])
p_b <- p_b +
  geom_errorbar(data = ft_pool, aes(xi, ymin = lo95, ymax = hi95), width = 0.1, linewidth = 1.2, colour = pcol) +
  geom_point(data = ft_pool, aes(xi, estimate), size = 3.2, colour = pcol, shape = pshp) +
  scale_x_continuous(breaks = seq_along(shares), labels = shares) +
  facet_wrap(~strip) + labs(x = NULL, y = NULL) + base_theme
# size legend for (b), taken from a legend-only plot
leg_b <- get_legend(ggplot(ft_pool, aes(xi, estimate, colour = size_f, shape = size_f)) + geom_point(size = 3.2) +
  geom_errorbar(aes(ymin = lo95, ymax = hi95), width = 0) +
  scale_colour_manual(values = size_grey, name = "Encoder") + scale_shape_manual(values = size_shp, name = "Encoder") +
  base_theme + guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1)))
leg_row1 <- get_legend(p_a)

# ================= Row 2 left: (c) wars ========================================
# Dark2 slots 7-8 are the only Dark2 colours not used in row 1; the other two
# come from Okabe-Ito (blue, sky blue), which are not used elsewhere.
war_cols <- c(dark2[7], dark2[8], "#0072B2", "#56B4E9")
war_lab <- c("Myanmar 2021" = "Myanmar\n2021", "Ecuador 2022" = "Ecuador\n2022",
             "Ukraine 2022" = "Ukraine\n2022", "Iran 2022" = "Iran\n2022",
             "Sudan 2023" = "Sudan\n2023")
k_lab <- c("1" = "1 month", "3" = "3 months", "6" = "6 months", "12" = "12 months")
dc <- d %>% filter(panel == "b") %>%
  mutate(war_f = factor(war_lab[unit], levels = war_lab),
         k_f = factor(k_lab[x], levels = k_lab),
         strip = "(c) Fine-tuned vs. scratch, post-2020 war onsets")
pdg <- position_dodge(width = 0.7)
# (c) S/M/L lines across months of war data; wars as rows, labels on the left
oc <- read.csv(f_onset, stringsAsFactors = FALSE, comment.char = "#")
stopifnot(nrow(oc) == 60)
oc <- oc[oc$war != "Sudan 2023", ]   # main text: rule-selected onsets only; Sudan (hand-picked) in the appendix
stopifnot(nrow(oc) == 48)
wars_c <- c("Ukraine 2022", "Myanmar 2021", "Ecuador 2022", "Iran 2022")   # ordered by mean gain across sizes and months, largest first
iso_c <- c("Myanmar 2021" = "MMR 2021", "Ecuador 2022" = "ECU 2022", "Ukraine 2022" = "UKR 2022", "Iran 2022" = "IRN 2022", "Sudan 2023" = "SDN 2023")
oc <- oc %>% mutate(size_f = factor(size_lab[size], levels = size_lab),
                    war_f = factor(iso_c[war], levels = iso_c[wars_c]),
                    strip = "(c) Fine-tuned vs. scratch, post-2020 war onsets")
p_c <- ggplot(oc, aes(factor(k, levels = c(1, 3, 6, 12)), estimate, colour = size_f, shape = size_f)) + zero +
  geom_errorbar(aes(ymin = lo95, ymax = hi95), width = 0, linewidth = 1.3, position = position_dodge(width = 0.65)) +
  geom_point(size = 3.2, position = position_dodge(width = 0.65)) +
  scale_x_discrete() +
  scale_y_continuous(breaks = c(-0.2, 0, 0.2)) +
  scale_colour_manual(values = size_grey, name = "Encoder") +
  scale_shape_manual(values = size_shp, name = "Encoder") +
  facet_grid(war_f ~ strip) +
  labs(x = "Months", y = "\u0394 PR-AUC") + base_theme +
  theme(strip.text.y.right = element_text(angle = -90, size = 12, hjust = 0.5, vjust = 0.5, margin = margin(2, 3, 2, 3)),
        panel.spacing.y = unit(0.3, "lines"), legend.key.width = unit(2.2, "lines"),
        axis.text.y = element_text(size = 10))

# ================= Row 2 right: (d) Brazil, size on x, share as colour =======
share_lev <- c("0.25%", "1%", "5%", "10%", "100%")
share_cols <- viridisLite::viridis(5, end = 0.85)
dd <- d %>% filter(panel == "c") %>%
  mutate(size_f = factor(unit, levels = c("S", "M", "L"),
                         labels = c("Small\nencoder", "Medium\nencoder", "Large\nencoder")),
         share_f = factor(x, levels = share_lev),
         strip = "(d) Brazil homicide, pretrained vs. random encoder")
pdg5 <- position_dodge(width = 0.75)
p_d <- ggplot(dd, aes(size_f, estimate, colour = share_f, shape = share_f)) + zero +
  geom_errorbar(aes(ymin = lo95, ymax = hi95), width = 0, linewidth = 1.3, position = pdg5) +
  geom_point(size = 3, position = pdg5) +
  scale_colour_manual(values = share_cols, name = "Share of local data") +
  scale_shape_manual(values = c(16, 17, 15, 18, 8), name = "Share of local data") +
  facet_wrap(~strip) + labs(x = NULL, y = "% deviance reduction") + base_theme

leg_c <- get_legend(p_c)
leg_d <- get_legend(p_d)

# ================= assemble: 2 x 2 grid, legends in their own rows =============
nl <- theme(legend.position = "none")
legs_top <- wrap_elements(full = (wrap_elements(full = leg_row1) | wrap_elements(full = leg_b)) + plot_layout(widths = c(1.55, 1)))
fig <- (p_a + nl) + (p_b + nl) +
  legs_top +
  (p_c + nl) + (p_d + nl) +
  wrap_elements(full = leg_c) + wrap_elements(full = leg_d) +
  plot_layout(design = "AB\nCC\nDE\nFG", widths = c(1, 1),
              heights = c(1, 0.08, 1.1, 0.08)) +
  plot_annotation(caption = paste0(
    "(a): black point and bar are the pooled estimate with a 95% interval from a 5\u00b0-block bootstrap; coloured points are region averages over seeds.\n",
    "(b): pooled estimate per encoder (grey to black) with 95% block intervals", if (SHOW_REGIONS_B) "; pale coloured points are region averages, placed beside the encoder they belong to (S left, M centre, L right)" else "", ".\n",
    "(c) and (d): estimates with 95% 5\u00b0-block bootstrap intervals."),
    theme = theme(plot.caption = element_text(size = 11, hjust = 0)))
ggsave(paste0(OUT_STEM, ".png"), fig, width = 15, height = 13.5, dpi = 200)
ggsave(paste0(OUT_STEM, ".pdf"), fig, width = 15, height = 13.5, device = cairo_pdf)
