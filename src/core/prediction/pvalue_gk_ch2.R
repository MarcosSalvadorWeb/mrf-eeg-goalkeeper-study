library(tidyverse)
library(yardstick)
library(furrr)
library(ggpubr) # Para um visual mais limpo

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

# --- 1. Configurações e Paralelismo ---
# Booleano principal deste script:
# FALSE -> modo completo
# TRUE  -> modo teste
SCRIPT_TEST_MODE <- TRUE

mode_config <- if (SCRIPT_TEST_MODE) {
  list(
    mode_name = "test",
    path_data = file.path(project_root, "results", "Test", "Prediction_Tests", "predicoes_modelos.csv"),
    output_dir = file.path(project_root, "results", "Test", "Prediction_Tests", "pvalue_gk_ch2"),
    B_perm = 200
  )
} else {
  list(
    mode_name = "complete",
    path_data = file.path(project_root, "results", "Prediction_Tests", "predicoes_modelos.csv"),
    output_dir = file.path(project_root, "results", "Prediction_Tests", "pvalue_gk_ch2"),
    B_perm = 5000
  )
}

path_data <- mode_config$path_data
output_dir <- mode_config$output_dir
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
modelo_alvo <- "OvR_Logistic_Union"
B_perm <- mode_config$B_perm

plan(multisession, workers = parallel::detectCores() - 1)

# --- 2. Preparação dos Dados ---
df_test <- read.csv(path_data) %>%
  filter(Target == "gk_ch", Partition == "test", Model == modelo_alvo) %>%
  mutate(across(c(y_true, y_pred), ~factor(.x, levels = c(0, 1, 2))))

# --- 3. Função de Métricas Multiclasse ---
calc_all_metrics <- function(data) {
  # Métricas de Classe (Hard Predictions)
  met_class <- metrics(data, truth = y_true, estimate = y_pred) %>%
    filter(.metric %in% c("f_meas", "bal_accuracy"))
  
  # Métricas Probabilísticas (Soft Predictions)
  # roc_auc (Hand-Till), mn_log_loss e brier_class
  met_prob <- data %>%
    mutate(across(starts_with("prob_"), ~as.numeric(.x))) %>%
    {
      bind_rows(
        roc_auc(., truth = y_true, starts_with("prob_")),
        mn_log_loss(., truth = y_true, starts_with("prob_")),
        brier_class(., truth = y_true, starts_with("prob_"))
      )
    }
  
  bind_rows(met_class, met_prob) %>%
    select(.metric, .estimate) %>%
    pivot_wider(names_from = .metric, values_from = .estimate)
}

# --- 4. Processamento via Permutação ---
set.seed(123)
res_full <- df_test %>%
  group_split(ID) %>%
  future_map_dfr(function(d) {
    vol_id <- unique(d$ID)
    
    # Valor Real
    obs <- calc_all_metrics(d) %>% mutate(Tipo = "Real")
    
    # Acaso (Nula)
    null_dist <- map_dfr(1:B_perm, ~{
      d %>% mutate(y_true = sample(y_true)) %>% calc_all_metrics()
    })
    
    acaso <- null_dist %>%
      summarise(across(where(is.numeric), ~mean(.x, na.rm = TRUE))) %>%
      mutate(Tipo = "Acaso")
    
    bind_rows(obs, acaso) %>% mutate(ID = vol_id)
  }, .options = furrr_options(seed = TRUE), .progress = TRUE)

# --- 5. Testes Estatísticos (Wilcoxon Pareado) ---
testes_estatisticos <- res_full %>%
  pivot_longer(cols = -c(ID, Tipo), names_to = "Metrica") %>%
  pivot_wider(names_from = Tipo, values_from = value) %>%
  group_by(Metrica) %>%
  summarise(
    p_value = wilcox.test(Real, Acaso, paired = TRUE, 
                          alternative = if_else(unique(Metrica) %in% c("mn_log_loss", "brier_class"), 
                                                "less", "greater"))$p.value,
    ganho_medio = mean(Real - Acaso, na.rm = TRUE)
  )

print(testes_estatisticos)

# --- 6. Visualização "Legal" e Simples ---
# Organiza os nomes para o gráfico
res_plot <- res_full %>%
  pivot_longer(cols = -c(ID, Tipo), names_to = "Metrica") %>%
  mutate(Metrica = case_when(
    Metrica == "bal_accuracy" ~ "Bal. Accuracy",
    Metrica == "roc_auc"      ~ "ROC AUC",
    Metrica == "f_meas"       ~ "F1-Score",
    Metrica == "mn_log_loss"  ~ "Log Loss (↓)",
    Metrica == "brier_class"  ~ "Brier Score (↓)",
    TRUE ~ Metrica
  ))

ggplot(res_plot, aes(x = Tipo, y = value, color = Tipo)) +
  geom_jitter(width = 0.1, alpha = 0.5, size = 2) +
  geom_line(aes(group = ID), color = "gray", alpha = 0.3) +
  stat_summary(fun = mean, geom = "point", shape = 18, size = 4, color = "black") +
  facet_wrap(~Metrica, scales = "free_y", nrow = 2) +
  scale_color_manual(values = c("Acaso" = "#E63946", "Real" = "#1D3557")) +
  theme_pubr() + # Tema limpo e acadêmico
  labs(title = "Comparação de Performance Individual por Voluntário",
       subtitle = paste("Modelo:", modelo_alvo, "| Permutações B =", B_perm),
       x = NULL, y = "Valor da Métrica") +
  theme(legend.position = "none", strip.background = element_rect(fill = "#F1FAEE"))

# Salvar
write.csv(
  res_full,
  file.path(output_dir, paste0("res_COMPLETO_", modelo_alvo, ".csv")),
  row.names = FALSE
)

cat("\nModo de execucao:", mode_config$mode_name, "\n")
cat("Arquivo salvo em:", file.path(output_dir, paste0("res_COMPLETO_", modelo_alvo, ".csv")), "\n")


# --- 6. Visualização "Legal", Simples e Organizada (1x3) ---

# Primeiro, vamos garantir que as métricas fiquem na ordem que você deseja
res_plot <- res_full %>%
  pivot_longer(cols = -c(ID, Tipo), names_to = "Metrica") %>%
  mutate(Metrica = case_when(
    Metrica == "bal_accuracy" ~ "Bal. Accuracy",
    Metrica == "roc_auc"      ~ "ROC AUC",
    Metrica == "f_meas"       ~ "F1-Score",
    Metrica == "mn_log_loss"  ~ "Log Loss (↓)",
    Metrica == "brier_class"  ~ "Brier Score (↓)",
    TRUE ~ Metrica
  )) %>%
  # Transforma em fator para garantir a ordem visual no gráfico
  mutate(Metrica = factor(Metrica, levels = c("ROC AUC", "Bal. Accuracy", "F1-Score", 
                                              "Log Loss (↓)", "Brier Score (↓)")))

ggplot(res_plot, aes(x = Tipo, y = value, color = Tipo)) +
  # Linhas conectando os mesmos voluntários (vão por trás)
  geom_line(aes(group = ID), color = "gray80", alpha = 0.4, size = 0.5) +
  # Pontos individuais com um pouco de espalhamento
  geom_jitter(width = 0.15, alpha = 0.6, size = 2.5) +
  # Média destacada
  stat_summary(fun = mean, geom = "point", shape = 18, size = 5, color = "black") +
  # O SEGREDO: ncol = 3 define o limite de colunas por linha
  facet_wrap(~Metrica, scales = "free_y", ncol = 3) + 
  # Cores elegantes
  scale_color_manual(values = c("Acaso" = "#E63946", "Real" = "#1D3557")) +
  theme_pubr(base_size = 12) + 
  labs(title = "Desempenho Individual: Modelo vs. Acaso",
       subtitle = paste("Modelo:", modelo_alvo, "| B =", B_perm, "permutações"),
       x = NULL, 
       y = "Score da Métrica") +
  theme(
    legend.position = "none",
    strip.text = element_text(face = "bold"),
    strip.background = element_rect(fill = "#F1FAEE", color = "gray80"),
    panel.spacing = unit(1.5, "lines") # Dá um respiro entre os gráficos
  )
