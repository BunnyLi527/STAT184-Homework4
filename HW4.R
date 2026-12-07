# =========================================================
# STAT 184 - Homework 4
# =========================================================

library(caret)
library(rpart)
library(rpart.plot)
library(randomForest)

script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
output_dir <- if (length(script_arg) == 1) {
  dirname(normalizePath(sub("^--file=", "", script_arg)))
} else {
  getwd()
}

# =========================================================
# Question 1: Decision Tree
# =========================================================

# Question 1(a)
flowers <- datasets::iris
head(flowers)
dim(flowers)
table(flowers$Species)

# Question 1(b)
set.seed(1400)
train_rows <- createDataPartition(
  flowers$Species, p = 0.80, list = FALSE
)
train_data <- flowers[train_rows, ]
test_data <- flowers[-train_rows, ]

data.frame(
  training_rows = nrow(train_data),
  test_rows = nrow(test_data)
)
table(train_data$Species)
table(test_data$Species)

# Question 1(c)
control <- trainControl(method = "none")
set.seed(1401)
tree_fit <- train(
  Species ~ ., data = train_data,
  method = "rpart",
  trControl = control,
  tuneGrid = data.frame(cp = 0.01)
)
tree_fit

png(file.path(output_dir, "Q1_tree.png"), width = 1200, height = 900, res = 150)
rpart.plot(tree_fit$finalModel, extra = 0)
dev.off()

# Question 1(d)
tree_pred <- predict(tree_fit, newdata = test_data)
tree_results <- data.frame(
  observed = test_data$Species,
  predicted = tree_pred
)
head(tree_results)
length(tree_pred)

# Question 1(e)
tree_cm <- confusionMatrix(
  data = tree_pred,
  reference = test_data$Species
)
tree_cm$table

# Question 1(f)
# The first split uses Petal.Length at a cutoff of 2.4.
# One terminal node predicts the species setosa.

# =========================================================
# Question 2: Random Forest
# =========================================================

# Question 2(a)
set.seed(1402)
forest_25 <- train(
  Species ~ ., data = train_data, method = "rf",
  trControl = control, tuneGrid = data.frame(mtry = 2),
  ntree = 25, importance = TRUE
)

set.seed(1402)
forest_100 <- train(
  Species ~ ., data = train_data, method = "rf",
  trControl = control, tuneGrid = data.frame(mtry = 2),
  ntree = 100, importance = TRUE
)

set.seed(1402)
forest_500 <- train(
  Species ~ ., data = train_data, method = "rf",
  trControl = control, tuneGrid = data.frame(mtry = 2),
  ntree = 500, importance = TRUE
)
forest_500

# Question 2(b)
forest_comparison <- data.frame(
  trees = c(25, 100, 500),
  oob_error = c(
    forest_25$finalModel$err.rate[25, "OOB"],
    forest_100$finalModel$err.rate[100, "OOB"],
    forest_500$finalModel$err.rate[500, "OOB"]
  )
)
forest_comparison

oob_comparison_plot <- ggplot(
  forest_comparison, aes(trees, oob_error)
) +
  geom_line() +
  geom_point(size = 3) +
  scale_x_continuous(breaks = c(25, 100, 500)) +
  scale_y_continuous(limits = c(0, NA)) +
  labs(
    x = "Number of trees",
    y = "OOB error (proportion)",
    title = "Three random forests: same data and mtry"
  ) +
  theme_bw()
print(oob_comparison_plot)
ggsave(
  file.path(output_dir, "Q2_oob_comparison.png"),
  oob_comparison_plot, width = 8, height = 6, dpi = 150
)

# Question 2(c)
# The 25-tree, 100-tree, and 500-tree forests are tied for the
# lowest OOB error, with an OOB error of approximately 0.05.
# The OOB error does not decrease as the number of trees increases;
# it remains essentially unchanged across all three forests.

# Question 2(d)
oob_curve <- data.frame(
  trees = 1:500,
  oob_error = forest_500$finalModel$err.rate[, "OOB"]
)

oob_curve_plot <- ggplot(oob_curve, aes(trees, oob_error)) +
  geom_line() +
  scale_y_continuous(limits = c(0, NA)) +
  labs(
    x = "Number of trees used so far",
    y = "OOB error (proportion)",
    title = "OOB error as the 500-tree forest grows"
  ) +
  theme_bw()
print(oob_curve_plot)
ggsave(
  file.path(output_dir, "Q2_oob_curve.png"),
  oob_curve_plot, width = 8, height = 6, dpi = 150
)

# During the first 100 trees, the OOB error fluctuates around 0.05-0.06.
# After about 100 trees, it settles near 0.05 and remains stable.

# Question 2(e)
forest_importance <- varImp(forest_500)
forest_importance
plot(forest_importance)

png(
  file.path(output_dir, "Q2_variable_importance.png"),
  width = 1200, height = 900, res = 150
)
print(plot(forest_importance))
dev.off()

# Petal.Width has the largest displayed importance score, with
# Petal.Length also showing relatively high importance.

# Question 2(f)
forest_pred <- predict(forest_500, newdata = test_data)
length(forest_pred)

forest_cm <- confusionMatrix(
  data = forest_pred,
  reference = test_data$Species
)
forest_cm$table
