# =========================================================
# ANÁLISE COMPARATIVA DE MODELOS (VERSÃO LIMPA E BONITA)
# Inclui:
# 1. Métricas por voluntário
# 2. Teste de Permutação
# 3. Ranking Geral
# 4. Wilcoxon Global
# 5. Friedman
# 6. Escolha do Melhor Modelo
# 7. Tabela Final do Melhor Modelo
# =========================================================

library(tidyverse)
library(yardstick)
library(rstatix)
library(knitr)
library(kableExtra)

# Resolve caminhos a partir do próprio script para não depender do diretório atual.
get_script_path <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0) {
    return(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = FALSE))
  }
  if (!is.null(sys.frames()[[1]]$ofile)) {
    return(normalizePath(sys.frames()[[1]]$ofile, mustWork = FALSE))
  }
  return(normalizePath(getwd(), mustWork = FALSE))
}

script_path <- get_script_path()
script_dir <- if (file.info(script_path)$isdir) script_path else dirname(script_path)
project_root <- normalizePath(file.path(script_dir, "..", "..", ".."), mustWork = FALSE)

# ---------------------------------------------------------
# 0. CONFIGURAÇÕES
# ---------------------------------------------------------
# Booleano principal deste script:
# FALSE -> modo completo
# TRUE  -> modo teste

SCRIPT_TEST_MODE <- TRUE

mode_config <- if (SCRIPT_TEST_MODE) {
  list(
    mode_name = "test",
    path_data = file.path(project_root, "results", "Test", "Prediction_Tests", "predicoes_modelos.csv"),
    dir_saida = file.path(project_root, "results", "Test", "Prediction_Tests", "resultado_modelos_novo"),
    B_perm = 100
  )
} else {
  list(
    mode_name = "complete",
    path_data = file.path(project_root, "results", "Prediction_Tests", "predicoes_modelos.csv"),
    dir_saida = file.path(project_root, "results", "Prediction_Tests", "resultado_modelos_novo"),
    B_perm = 1000
  )
}

path_data <- mode_config$path_data
dir_saida <- mode_config$dir_saida
dir.create(dir_saida, showWarnings = FALSE, recursive = TRUE)

B_perm <- mode_config$B_perm
set.seed(123)

# ---------------------------------------------------------
# 1. CARREGAMENTO
# ---------------------------------------------------------
data <- read.csv(path_data)

modelos <- c(
  "DirectionalLogistic",
  "MultinomialLR_Union",
  "OvO_Logistic_Union",
  "EmpiricalMRF_Union", 
  "OvR_Logistic_Union"
)

df <- data %>%
  filter(
    Target == "gk_ch",
    Partition == "test",
    Model %in% modelos
  ) %>%
  mutate(
    y_true = factor(y_true, levels = c(0,1,2)),
    y_pred = factor(y_pred, levels = c(0,1,2)),
    ID = factor(ID)
  )

# ---------------------------------------------------------
# 2. FUNÇÃO DE MÉTRICAS
# ---------------------------------------------------------
calc_metrics <- function(d){
  
  ll <- mn_log_loss(d, truth = y_true, prob_0, prob_1, prob_2)$.estimate
  acc <- accuracy(d, truth = y_true, estimate = y_pred)$.estimate
  f1  <- f_meas(d, truth = y_true, estimate = y_pred,
                estimator = "macro")$.estimate
  
  y_mat <- model.matrix(~ y_true - 1, data = d)
  p_mat <- as.matrix(d[,c("prob_0","prob_1","prob_2")])
  
  brier <- mean(rowSums((p_mat - y_mat)^2))
  
  tibble(
    Accuracy = acc,
    Macro_F1 = f1,
    LogLoss = ll,
    Brier = brier
  )
}

# ---------------------------------------------------------
# 3. LOOP PRINCIPAL
# ---------------------------------------------------------
resultado <- list()
k <- 1

for(vol in levels(df$ID)){
  
  for(mod in modelos){
    
    d <- df %>% filter(ID == vol, Model == mod)
    
    if(nrow(d) == 0) next
    
    obs <- calc_metrics(d)
    
    # ---------------------------
    # PERMUTAÇÃO
    # ---------------------------
    perm_ll <- replicate(B_perm, {
      
      d_perm <- d
      d_perm$y_true <- sample(d_perm$y_true)
      
      calc_metrics(d_perm)$LogLoss
      
    })
    
    p_val <- (sum(perm_ll <= obs$LogLoss) + 1)/(B_perm + 1)
    
    resultado[[k]] <- tibble(
      ID = vol,
      Model = mod,
      Accuracy = obs$Accuracy,
      Macro_F1 = obs$Macro_F1,
      LogLoss = obs$LogLoss,
      Brier = obs$Brier,
      Null_LogLoss = mean(perm_ll),
      p_value = p_val
    )
    
    k <- k + 1
  }
}

df_final <- bind_rows(resultado)

write.csv(
  df_final,
  file.path(dir_saida,"resultados_individuais.csv"),
  row.names = FALSE
)

# ---------------------------------------------------------
# 4. RANKING GERAL
# ---------------------------------------------------------
ranking <- df_final %>%
  group_by(Model) %>%
  summarise(
    Accuracy = mean(Accuracy),
    Macro_F1 = mean(Macro_F1),
    LogLoss = mean(LogLoss),
    Brier = mean(Brier),
    Significativos = sum(p_value < 0.05),
    Total = n(),
    .groups = "drop"
  ) %>%
  arrange(LogLoss)

print(ranking)

write.csv(
  ranking,
  file.path(dir_saida,"ranking_modelos.csv"),
  row.names = FALSE
)

# ---------------------------------------------------------
# 5. TESTE GLOBAL (WILCOXON)
# ---------------------------------------------------------
wilcox_global <- df_final %>%
  group_by(Model) %>%
  summarise(
    p_global =
      wilcox.test(
        LogLoss,
        Null_LogLoss,
        paired = TRUE,
        alternative = "less"
      )$p.value,
    .groups = "drop"
  )

print(wilcox_global)

write.csv(
  wilcox_global,
  file.path(dir_saida,"wilcoxon_global.csv"),
  row.names = FALSE
)

# ---------------------------------------------------------
# 6. TESTE DE FRIEDMAN
# ---------------------------------------------------------
fried_acc <- df_final %>%
  friedman_test(Accuracy ~ Model | ID)

fried_f1 <- df_final %>%
  friedman_test(Macro_F1 ~ Model | ID)

fried_ll <- df_final %>%
  friedman_test(LogLoss ~ Model | ID)

fried_br <- df_final %>%
  friedman_test(Brier ~ Model | ID)

cat("\n===========================\n")
cat("FRIEDMAN TEST\n")
cat("===========================\n")

print(fried_acc)
print(fried_f1)
print(fried_ll)
print(fried_br)

# ---------------------------------------------------------
# 7. RANKING POR POSIÇÃO MÉDIA
# ---------------------------------------------------------
rank_final <- df_final %>%
  group_by(ID) %>%
  mutate(
    r_acc = rank(-Accuracy),
    r_f1  = rank(-Macro_F1),
    r_ll  = rank(LogLoss),
    r_br  = rank(Brier)
  ) %>%
  ungroup() %>%
  group_by(Model) %>%
  summarise(
    Rank_Global = mean(c(
      mean(r_acc),
      mean(r_f1),
      mean(r_ll),
      mean(r_br)
    )),
    .groups = "drop"
  ) %>%
  arrange(Rank_Global)

print(rank_final)

write.csv(
  rank_final,
  file.path(dir_saida,"ranking_friedman.csv"),
  row.names = FALSE
)

# ---------------------------------------------------------
# 8. MELHOR MODELO
# ---------------------------------------------------------
melhor_modelo <- "MultinomialLR_Union"

cat("\nMelhor modelo global:", melhor_modelo, "\n")

# ---------------------------------------------------------
# 9. TABELA FINAL
# ---------------------------------------------------------
tabela_final <- df_final %>%
  filter(Model == "MultinomialLR_Union") %>%
  mutate(
    Significativo = ifelse(p_value < 0.05, "Sim", "Não")
  ) %>%
  arrange(p_value)

write.csv(
  tabela_final,
  file.path(
    dir_saida,
    paste0("melhor_modelo_", melhor_modelo, ".csv")
  ),
  row.names = FALSE
)

# ---------------------------------------------------------
# 10. TABELA BONITA
# ---------------------------------------------------------
kable(
  tabela_final,
  caption = paste("Resultados por Voluntário -", melhor_modelo),
  digits = 4,
  align = "c"
) %>%
  kable_styling(
    full_width = FALSE,
    bootstrap_options = c("striped","hover","condensed")
  ) %>%
  row_spec(0, bold = TRUE, color = "white", background = "black")

# ---------------------------------------------------------
# 11. GRÁFICO
# ---------------------------------------------------------
ggplot(df_final,
       aes(x = Model,
           y = Accuracy,
           fill = Model)) +
  geom_boxplot(alpha = 0.8) +
  coord_flip() +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none") +
  labs(
    title = "Accuracy por Modelo",
    x = "",
    y = "Accuracy"
  )

# ---------------------------------------------------------
# 12. FINAL
# ---------------------------------------------------------
cat("\nModo de execucao:", mode_config$mode_name, "\n")
cat("Arquivos salvos em:", dir_saida, "\n")
cat("1. resultados_individuais.csv\n")
cat("2. ranking_modelos.csv\n")
cat("3. wilcoxon_global.csv\n")
cat("4. ranking_friedman.csv\n")
cat("5. melhor_modelo_", "MultinomialLR", ".csv\n", sep="")

# ANÁLISE DE BRIER 
data = read.csv(file.path(dir_saida, "resultados_individuais.csv"))
data = data[data$Model == "OvR_Logistic_Union",]
mean(data$Brier)
median(data$Brier)
mean(ifelse(data$Brier < 0.66,1,0))

# ANÁLISE DE LOGLOSS
mean(data$LogLoss)
median(data$LogLoss)
mean(ifelse(data$LogLoss < 1.1,1,0))

# ANÁLISE DE ACURÁCIA 
mean(data$Accuracy)
median(data$Accuracy)
mean(ifelse(data$Accuracy > 0.33,1,0))
