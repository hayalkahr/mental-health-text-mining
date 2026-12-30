# Text Mining on Mental Health Posts

Can unsupervised methods recover meaningful themes in mental health forum posts, and how does a supervised model compare?

**Authors:** Hayal Kahraman, María Del Mar Conde Cambón (University of Bologna, 2026)

## Data
"Sentiment Analysis for Mental Health" (Kaggle), 53,043 posts, 7 labels. Data is not included in this repository.

## Methods
- R: preprocessing, Bing and NRC sentiment lexicons, Mixture of Unigrams, LDA, K-means (stratified sample, 2,857 posts)
- R (extension by Hayal Kahraman): TF-IDF + multinomial logistic regression (glmnet)

## Results (unsupervised)
| Method | Clusters | ARI |
|---|---|---|
| K-means | 7 | 0.095 |
| Mixture of Unigrams | 5 | 0.075 |
| LDA | 5 | 0.009 |

Agreement with the labels is low. Mixture of Unigrams still gave interpretable themes (e.g. work stress, acute distress).

## Results (supervised)
_To be added after running `Rscript classify.R`._

## Limitations
Labels are noisy and overlapping, lexicons ignore negation, and this is not a diagnostic tool.
