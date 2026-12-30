# Supervised baseline: TF-IDF + logistic regression (glmnet)
# Data: Kaggle "Sentiment Analysis for Mental Health" (statement, status)
library(tm)
library(glmnet)

set.seed(123)
df <- read.csv("Combined Data.csv", stringsAsFactors = FALSE)[, c("statement", "status")]
df <- df[!is.na(df$statement) & df$statement != "", ]
df <- df[!duplicated(df$statement), ]   # avoid train/test leakage
df$status <- factor(df$status)

# Stratified 80/20 split
train <- unlist(lapply(split(seq_len(nrow(df)), df$status),
                       function(i) sample(i, floor(0.8 * length(i)))))

make_dtm <- function(text, control = list()) {
  corpus <- VCorpus(VectorSource(iconv(text, to = "UTF-8", sub = "")))
  DocumentTermMatrix(corpus, control = c(list(removePunctuation = TRUE,
                                              removeNumbers = TRUE), control))
}
to_sparse <- function(d) Matrix::sparseMatrix(i = d$i, j = d$j, x = d$v,
                                              dims = dim(d), dimnames = dimnames(d))

# Vocabulary and IDF come from the training set only
dtm_train <- removeSparseTerms(make_dtm(df$statement[train]), 0.999)
dtm_test  <- make_dtm(df$statement[-train], list(dictionary = Terms(dtm_train)))
x_train <- to_sparse(dtm_train)
x_test  <- to_sparse(dtm_test)[, colnames(x_train)]
idf <- log(nrow(x_train) / Matrix::colSums(x_train > 0))
x_train <- x_train %*% Matrix::Diagonal(x = idf)
x_test  <- x_test  %*% Matrix::Diagonal(x = idf)

fit  <- cv.glmnet(x_train, df$status[train], family = "multinomial", nfolds = 5)
pred <- factor(predict(fit, x_test, s = "lambda.1se", type = "class")[, 1],
               levels = levels(df$status))
truth <- df$status[-train]
cm <- table(Actual = truth, Predicted = pred)

f1 <- 2 * diag(cm) / (rowSums(cm) + colSums(cm))
cat("Majority-class accuracy:", round(max(table(truth)) / length(truth), 3), "\n")
cat("Model accuracy:         ", round(mean(pred == truth), 3), "\n")
cat("Macro-F1:               ", round(mean(f1), 3), "\n")
print(round(prop.table(cm, 1), 2))
