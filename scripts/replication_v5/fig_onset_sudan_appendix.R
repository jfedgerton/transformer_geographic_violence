# Appendix figure: Sudan 2023 onset (hand-picked before the onset rule), fine-tuned vs scratch, S/M/L by month.
# Usage (repo root): Rscript scripts/replication_v5/fig_onset_sudan_appendix.R [data_dir] [out_dir]
library(ggplot2); library(dplyr)
args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1) args[1] else "scripts/replication_v5"
out_dir  <- if (length(args) >= 2) args[2] else "figures_tables/v5"
f_onset <- file.path(data_dir, "fig_results_main_onset_SML.csv")
stopifnot(file.exists(f_onset))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
d <- read.csv(f_onset, stringsAsFactors = FALSE, comment.char = "#") %>% filter(war == "Sudan 2023")
stopifnot(nrow(d) == 12)
d$size_f <- factor(c(S = "Small", M = "Medium", L = "Large")[d$size], levels = c("Small", "Medium", "Large"))
d$k_f <- factor(d$k, levels = c(1, 3, 6, 12)); d$strip <- "Sudan 2023 (hand-picked before the onset rule)"
pd <- position_dodge(width = 0.65)
p <- ggplot(d, aes(k_f, estimate, colour = size_f, shape = size_f)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
  geom_errorbar(aes(ymin = lo95, ymax = hi95), width = 0, linewidth = 1.3, position = pd) +
  geom_point(size = 3.2, position = pd) +
  scale_colour_manual(values = c(Small = "grey65", Medium = "grey40", Large = "black"), name = "Encoder") +
  scale_shape_manual(values = c(Small = 15, Medium = 17, Large = 16), name = "Encoder") +
  facet_wrap(~strip) + labs(x = "Months", y = "\u0394 PR-AUC") +
  theme_bw(base_size = 15) + theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
    strip.background = element_rect(fill = "grey92"), strip.text = element_text(hjust = 0, size = 14),
    axis.text = element_text(size = 13, colour = "black"), legend.position = "bottom")
ggsave(file.path(out_dir, "fig_onset_sudan_appendix.png"), p, width = 8, height = 5.5, dpi = 200)
ggsave(file.path(out_dir, "fig_onset_sudan_appendix.pdf"), p, width = 8, height = 5.5, device = cairo_pdf)
