# Main results figure (2x2): (a) pretrained vs random encoder, all local data, S/M/L;
# (b) fine-tuned vs scratch by local data share (M); (c) fine-tuned vs scratch, post-2020 war onsets;
# (d) Brazil homicide, pretrained vs random encoder, S/M/L by share.
# Usage (repo root): Rscript scripts/replication_v5/fig_results_main.R \
#   [scripts/replication_v5/fig_results_main_data.csv] [figures_tables/v5]
# Data are transcribed from the result files (see the data file's header comment and pipeline/README.md):
#   a: outputs/bootstrap_ci_{S,M,L}_fullsrc_block5_msfix(_rand) -> pretrained minus random, incidence, B_temporal
#   b: outputs/bootstrap_ft_fullsrc_M_full_block5.csv (as-run months_since; regenerate after the msfix FT rerun)
#   c: _claude_scratch/onset_boot_post2020.csv (block5 columns; onset runs not yet in the pipeline)
#   d: outputs/crossdomain/xd_{s,m}_boot.csv, C1 nested, rand_emb_base vs emb_base, rel_reduction x 100, ci_2way
# Panel letters in the data column `panel`: d->(a), a->(b), b->(c), c->(d) (historical labels).
library(ggplot2)
library(dplyr)
library(patchwork)

args <- commandArgs(trailingOnly = TRUE)
data_csv <- if (length(args) >= 1) args[1] else "scripts/replication_v5/fig_results_main_data.csv"
out_dir  <- if (length(args) >= 2) args[2] else "figures_tables/v5"
stopifnot(file.exists(data_csv))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
d <- read.csv(data_csv, stringsAsFactors = FALSE, comment.char = "#")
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
    scale_colour_manual(values = reg_cols, limits = reg_lab, name = "Held-out region") +
    scale_shape_manual(values = reg_shapes, limits = reg_lab, name = "Held-out region") +

    guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1)) +
    facet_wrap(~strip) + labs(x = NULL, y = "\u0394 PR-AUC") + base_theme
}

p_a <- region_panel("d", c("S", "M", "L"),
                    c("Small\nencoder", "Medium\nencoder", "Large\nencoder"),
                    "(a) Pretrained vs. random encoder, all local data")
p_b <- region_panel("a", c("0.25%", "0.5%", "0.75%", "1%", "2.5%", "5%", "10%"),
                    c("0.25%", "0.5%", "0.75%", "1%", "2.5%", "5%", "10%"),
                    "(b) Fine-tuned vs. scratch, by share of local data") +
  labs(y = NULL)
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
         strip = "(c) Fine-tuned vs. scratch, first months of post-2020 wars")
pdg <- position_dodge(width = 0.7)
p_c <- ggplot(dc, aes(war_f, estimate, colour = k_f, shape = k_f)) + zero +
  geom_errorbar(aes(ymin = lo95, ymax = hi95), width = 0, linewidth = 1.3, position = pdg) +
  geom_point(size = 3, position = pdg) +
  scale_colour_manual(values = war_cols, name = "War data used") +
  scale_shape_manual(values = c(16, 17, 15, 18), name = "War data used") +
  facet_wrap(~strip) + labs(x = NULL, y = "\u0394 PR-AUC") + base_theme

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
fig <- (p_a + nl) + (p_b + nl) +
  wrap_elements(full = leg_row1) +
  (p_c + nl) + (p_d + nl) +
  wrap_elements(full = leg_c) + wrap_elements(full = leg_d) +
  plot_layout(design = "AB\nCC\nDE\nFG", widths = c(1, 1),
              heights = c(1, 0.08, 1, 0.08)) +
  plot_annotation(caption = paste0(
    "(a) and (b): black point and bar are the pooled estimate with a 95% interval from a 5\u00b0-block bootstrap; ",
    "coloured points are region averages over seeds.\n",
    "(c) and (d): estimates with 95% 5\u00b0-block bootstrap intervals."),
    theme = theme(plot.caption = element_text(size = 11, hjust = 0)))
ggsave(file.path(out_dir, "fig_results_main.png"), fig, width = 15, height = 11.5, dpi = 200)
ggsave(file.path(out_dir, "fig_results_main.pdf"), fig, width = 15, height = 11.5, device = cairo_pdf)
