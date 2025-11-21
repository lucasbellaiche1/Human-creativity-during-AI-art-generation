library(readr)
library(dplyr)
library(irr)
library(ggplot2)
library(corrplot)
library(performance)
library(bayesplot)
library(lme4)
library(lmerTest)
library(Hmisc)
library(lavaan)
library(semPlot)


## load data
data <- read_csv("data_scored.csv")
head(data)
dim(data)

## demographics ----
unique_participants <- data %>%
  select(participant_id, age, gender) %>%  # Select only the columns of interest
  distinct(participant_id, .keep_all = TRUE)  # Keep all columns but remove duplicate rows based on 'participant_id'

## compute mean and standard error for age
age <- unique_participants$age
mean(age)
sd(age)/sqrt(length((age)))

# gender
table(unique_participants$gender)

## reliability ----
# define ratings
ratings <- data[, c("creativity_rating_1", "creativity_rating_2", "creativity_rating_3")]

# compute ICC
irr::icc(ratings, model= "twoway", type = "agreement", unit ="average")

## exploratory data analysis ----
hist(data$dalle_creativity)
hist(data$dat)
hist(data$wordsum)
hist(data$aut_originality)

## correlation matrix
cormat <- cor(data[,c("dalle_creativity", "wordset_dsi", "aut_originality", "dat",
                      "wordsum", "gf","age")],  use = "pairwise.complete.obs")
round(cormat, 3)
col_scale <- colorRampPalette(c("#053061", "#2166AC", "#4393C3", "#92C5DE", "#D1E5F0", "#FFFFFF", "#FDDBC7", "#F4A582", "#D6604D", "#B2182B", "#67001F"))
corrplot(cormat, method = "ellipse", tl.col = "black", diag = FALSE, type = "upper",
         is.corr = TRUE, col = col_scale(50), addCoef.col = "black", number.cex = 0.6)

# model fits ----
# standardize metric predictors
data$wordset_dsi <- scale(data$wordset_dsi)
data$aut_originality <- scale(data$aut_originality)
data$dat <- scale(data$dat)
data$age <- scale(data$age)
data$wordsum <- scale(data$wordsum)
data$gf <- scale(data$gf)

# Model 1
# wordset_dsi as predictor of DALL-E image creativity (controlling for age, gender, wordsum, gf, and prior experience with AI art)
fit_1 <- lmer(dalle_creativity ~ (1|participant_id) + wordset_dsi + age + gender + wordsum + gf + experience_with_AI_art, data = data)

# assumption checks
set.seed(123)
pp_check(fit_1)

# output
summary(fit_1)
confint(fit_1)

# Model 2
# AUT originality as predictor of DALL-E image creativity (controlling for age, gender, wordsum, gf, and prior experience with AI art)
fit_2 <- lmer(dalle_creativity ~ (1|participant_id) + aut_originality + age + gender + wordsum + gf + experience_with_AI_art, data = data)
summary(fit_2)
confint(fit_2)

# Model 3
# DAT as predictor of DALL-E image creativity (controlling for age, gender, wordsum, gf, and prior experience with AI art)
fit_3 <- lmer(dalle_creativity ~ (1|participant_id) + dat + age + gender + wordsum + gf + experience_with_AI_art, data = data)
summary(fit_3)
confint(fit_3)

# Model 4
# Previous experience as predictor of DALL-E image creativity (controlling for age, gender, wordsum, gf)
fit_3 <- lmer(dalle_creativity ~ (1|participant_id) + experience_with_AI_art + age + gender + wordsum + gf, data = data)
summary(fit_3)
confint(fit_3)


# Compute correlation matrix and p-values
cormat_res <- rcorr(as.matrix(data[,c("dalle_creativity", "wordset_dsi", "aut_originality", "dat",
                                      "wordsum", "gf","age")]), type = "pearson")
cormat <- cormat_res$r
pvals <- cormat_res$P
round_pvals <- round(pvals, 3)
round_pvals

## Mediation Model: Wordset_DSI as mediator of AUT on DALL-E Creativity
med.model.1 <- '
  wordset_dsi ~ a*aut_originality + gf                              # M ~ X (M-model)
  dalle_creativity ~ cp*aut_originality + b*wordset_dsi + gf        # Y ~ X + M (cp for c-prime; Y-model)
  ind := a*b                         # indirect effect
  tot := ind+cp                      # total effect 
  prop := ind/tot                    # proportion mediated
'

set.seed(123)
fit_mediation.1 <- lavaan::sem(med.model.1, data, se = "bootstrap", bootstrap = 1000)
parameterEstimates(fit_mediation.1, zstat = TRUE, pvalue = TRUE, boot.ci.type = "bca.simple")


## path diagram
m <- matrix(c(NA, "wordset_dsi", NA,
              "aut_originality", NA, "dalle_creativity",
              "gf", NA, NA), 
            byrow = TRUE, ncol = 3, nrow = 3)
semPaths(fit_mediation.1, whatLabels = "est", sizeMan = 10, edge.label.cex = 1, residuals = TRUE,
         style = "ram", nCharNodes = 0, nCharEdges = 0, layout = m, exoCov = FALSE)

mediation_out <- parameterEstimates(fit_mediation.1, zstat = FALSE, pvalue = FALSE, boot.ci.type = "bca.simple")
mediation_out %>% dplyr::filter(label != "")


## Mediation Model: Wordset_DSI as mediator of DAT on DALL-E Creativity
med.model.2 <- '
  wordset_dsi ~ a*dat + gf                     # M ~ X (M-model)
  dalle_creativity ~ cp*dat + b*wordset_dsi + gf        # Y ~ X + M (cp for c-prime; Y-model)
  ind := a*b                         # indirect effect
  tot := ind+cp                      # total effect 
  prop := ind/tot                    # proportion mediated
'

set.seed(123)
fit_mediation.2 <- lavaan::sem(med.model.2, data, se = "bootstrap", bootstrap = 1000)                           ## boostrap se's
parameterEstimates(fit_mediation.2, zstat = TRUE, pvalue = TRUE, boot.ci.type = "bca.simple")                 ## full output

## path diagram
m <- matrix(c(NA, "wordset_dsi", NA,
              "dat", NA, "dalle_creativity",
              "gf", NA, NA), 
            byrow = TRUE, ncol = 3, nrow = 3)
semPaths(fit_mediation.2, whatLabels = "est", sizeMan = 10, edge.label.cex = 1, residuals = TRUE,
         style = "ram", nCharNodes = 0, nCharEdges = 0, layout = m, exoCov = FALSE)

mediation_out <- parameterEstimates(fit_mediation.2, zstat = FALSE, pvalue = FALSE, boot.ci.type = "bca.simple")   ## we can ignore the warning
mediation_out %>% dplyr::filter(label != "")   
