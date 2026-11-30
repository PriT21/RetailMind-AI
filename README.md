# RETAILMIND AI — DAY 1 TO DAY 6 PROJECT GUIDE
**Workspace:** `Incremental Proj/notebooks/train.ipynb`\
**Main tabular dataset:** `data/Telco-Customer-Churn.csv`\
**Image dataset:** `myntradataset/`\
**Purpose:** Learn the complete machine-learning and deep-learning
workflow through one incremental project.

<h2 style="color: #334155; margin: 18px 0 8px 0;">1. Project overview</h2>

> **How to read this journal**
> Each day follows the same structure: **Goal → Why it matters → What to do → Results → Takeaway**.
> The guide distinguishes confirmed results from experiments whose final outputs were not recorded.

RetailMind AI has two practical parts:

1.  **Customer churn prediction:** Use customer details to predict
    whether a telecom customer will leave (`Churn = Yes`) or stay
    (`Churn = No`). This is a binary classification problem.
2.  **Fashion image classification:** Use product images to predict a
    broad fashion category. This is a multi-class image-classification
    problem.

The project develops from basic data preparation and traditional ML
models to neural networks and CNNs.

<h2 style="color: #0F766E; margin: 18px 0 8px 0;">2. Project structure</h2>

``` text
Incremental Proj/
├── data/
│   └── Telco-Customer-Churn.csv
├── myntradataset/
│   ├── images/
│   └── styles.csv
├── models/
│   ├── churn_pipeline.pkl
│   ├── churn_day2_champion.joblib
│   ├── churn_ann_day5.keras
│   └── retail_cnn_day6.keras
├── notebooks/
│   └── train.ipynb
├── src/
│   ├── __init__.py
│   ├── train.py
│   └── predict.py
├── test_prediction.py
├── requirements.txt
├── .gitignore
└── README.md
```

The model filenames above are the artifacts discussed in the project.
Confirm each file exists before treating it as saved. Day 3 and Day 4
final artifacts were not confirmed.

<h2 style="color: #7C3AED; margin: 22px 0 6px 0; padding-bottom: 4px; border-bottom: 1px solid #7C3AED;">DAY 01  |  FOUNDATION — FIRST ML PIPELINE</h2>
 First ML Pipeline: Customer Churn

### Goal

Build a first working classification model that predicts customer churn.
Start with Logistic Regression as a baseline so later models have
something to compare against.

### Dataset Understanding

`Telco-Customer-Churn.csv` contains 7,043 customers and 21 columns. Each
row describes one customer. Columns include tenure, contract, internet
service, monthly charges and total charges. The target is `Churn`, with
`Yes` and `No` values.

### What to Do

1.  **Load the CSV:** Use Pandas `read_csv()`.
2.  **Explore it:** Check `head()`, `shape`, `info()`, `describe()` and
    missing-value counts. Understand rows, columns, data types and
    possible issues.
3.  **Clean the data:** Convert `TotalCharges` to numeric using
    `pd.to_numeric(..., errors="coerce")`. Blank or invalid values
    become missing values.
4.  **Remove the ID:** Drop `customerID` from model inputs. It
    identifies a person but is not a useful churn feature.
5.  **Separate X and y:** `X` contains the customer features. `y`
    contains the churn answer, mapped to 1 for Yes and 0 for No.
6.  **Split the data:** Use an 80/20 train-test split with `stratify=y`.
    The recorded split was 5,634 training rows and 1,409 testing rows.
7.  **Preprocess numerical columns:** Fill missing values with the
    median and scale using `StandardScaler`.
8.  **Preprocess categorical columns:** Fill missing values with the
    most frequent value and use
    `OneHotEncoder(handle_unknown="ignore")`.
9.  **Combine preprocessing:** Use `ColumnTransformer`, then place it
    and Logistic Regression inside a Scikit-learn `Pipeline`.
10. **Train and evaluate:** Fit on training data and evaluate on the
    held-out test data.
11. **Save the complete pipeline:** Save preprocessing and model
    together so future predictions receive the same transformations.

## Why a pipeline?

A pipeline ensures that training and prediction use the same
preprocessing. It also helps prevent data leakage: imputers, scalers and
encoders are fitted on training data, not on the test set.

### Recorded Results

  Metric        Logistic Regression

-- 

  Accuracy                   80.55%
  Precision                  65.72%
  Recall                     55.88%
  ROC-AUC                    84.19%

Saved artifact discussed: `models/churn_pipeline.pkl`.

**Day 1 learning:** Understand the basic supervised-learning workflow:
data inspection → cleaning → feature/target split → train/test split →
preprocessing → model training → evaluation → saving.

<h2 style="color: #0F766E; margin: 22px 0 6px 0; padding-bottom: 4px; border-bottom: 1px solid #0F766E;">DAY 02  |  COMPARISON — CLASSIFICATION MODELS</h2>
 Compare Classification Algorithms

### Goal

Find out whether other algorithms identify churners better than the Day
1 baseline. Do not assume the model with the highest accuracy is
automatically the best.

## Models

-   **Logistic Regression:** The Day 1 baseline; a linear classification
    model.
-   **Decision Tree:** Learns a sequence of feature-based questions and
    decisions.
-   **Random Forest:** Combines predictions from many decision trees.
-   **SVM:** Learns a decision boundary that separates classes.

### What to Do

1.  Reuse the same train/test split and preprocessing approach from
    Day 1. This makes the comparison fair.
2.  Train Decision Tree, Random Forest and SVM alongside the baseline.
3.  Use `class_weight="balanced"` where configured. This gives more
    weight to the less frequent class during learning.
4.  Use `StratifiedKFold` cross-validation. Stratification keeps class
    proportions reasonably similar in each fold.
5.  Compare models using recall as the cross-validation scoring metric.
6.  Evaluate the selected models on the test set using accuracy,
    precision, recall and ROC-AUC.
7.  Select a champion based on the chosen objective and save it
    separately. Keep the Day 1 baseline too.

## Why recall?

Recall answers: "Out of all customers who actually churned, how many did
the model identify?" Missing a customer likely to leave may be costly,
so recall was chosen as the main selection metric. Higher recall can
also mean more false alarms, so the business trade-off matters.

### Cross-Validation Results

  Model             Mean CV Recall

-
  Decision Tree             0.4910
  Random Forest             0.6321
  SVM                       0.7793

### Test-Set Comparison

  Model                   Accuracy   Precision   Recall   ROC-AUC

- 

-- 

-- 

  Logistic Regression       80.55%      65.72%   55.88%    84.19%
  Decision Tree             73.17%      49.46%   48.66%    65.37%
  Random Forest             76.72%      55.42%   62.83%    82.24%
  SVM                       74.38%      51.15%   77.27%    82.11%

**Champion:** SVM, selected because it had the highest cross-validation
recall. Saved artifact discussed: `models/churn_day2_champion.joblib`.

**Day 2 learning:** Different algorithms make different trade-offs.
Select a model using the metric that matters for the problem, not
accuracy alone.

<h2 style="color: #C2410C; margin: 22px 0 6px 0; padding-bottom: 4px; border-bottom: 1px solid #C2410C;">DAY 03  |  OPTIMIZATION — TUNING & GENERALISATION</h2>
 Hyperparameter Tuning, Bias and Variance

### Goal

Improve promising models by searching for better settings, then
understand whether the model is underfitting or overfitting.

## What is a hyperparameter?

A hyperparameter is a setting chosen before model fitting. Examples
include:

-   Decision Tree: `max_depth`, `min_samples_split`, `min_samples_leaf`.
-   Random Forest: `n_estimators`, `max_depth`, `min_samples_leaf`.
-   SVM: `C`, `kernel`, and sometimes `gamma`.

### What to Do

1.  **Create parameter grids:** List a sensible range of settings to try
    for each candidate model.
2.  **Run GridSearchCV:** It tries parameter combinations and evaluates
    them using cross-validation.
3.  **Use recall scoring:** Keep the selection objective consistent with
    Day 2.
4.  **Inspect the search:** Review `best_params_`, `best_score_` and
    `best_estimator_`.
5.  **Compare training and validation scores:** A large gap can indicate
    overfitting.
6.  **Plot learning curves:** Show how training and validation
    performance change as more training examples are used.
7.  **Choose and save the tuned model:** Keep it as a new version rather
    than overwriting earlier artifacts.

## Understand the terms

-   **Underfitting / high bias:** The model performs poorly on both
    training and validation data. It may be too simple.
-   **Overfitting / high variance:** Training performance is very high
    but validation performance is much lower. The model may have
    memorised patterns specific to the training data.
-   **Learning curve:** A plot that helps show whether more data may
    help and how training and validation performance behave.

A filename such as `models/churn_v3.joblib` was discussed as a possible
tuned-model artifact.

**Completion note:** GridSearchCV, bias-variance analysis and learning
curves were discussed, but the final Day 3 scores and saved model were
not confirmed in the project conversation.

**Day 3 learning:** Day 2 asks which algorithm works better. Day 3 asks
how to tune it and whether it generalises to unseen data.

<h2 style="color: #2563EB; margin: 22px 0 6px 0; padding-bottom: 4px; border-bottom: 1px solid #2563EB;">DAY 04  |  FEATURE STRATEGY — ENGINEERING & PCA</h2>
 Feature Engineering, Feature Selection, PCA and Ensembles

### Goal

Improve the information given to the model and experiment with reducing
or transforming the feature set.

## Part A: Feature engineering

Feature engineering means creating useful new columns from existing data
and business knowledge.

Features discussed for churn included:

--
  Feature                             Meaning

-- 

--
  `tenure_group`                      Groups customers by how long they
                                      have stayed

  `avg_monthly_spend`                 Represents average monthly spending

  `is_month_to_month`                 Indicates a month-to-month contract

  `has_fiber`                         Indicates fiber internet service

  `is_electronic_check`               Indicates electronic-check payment

  `has_online_security`               Indicates whether online security
                                      is included

--

**What to do:** Inspect the original columns, create the derived
features, check their values, add them to the model inputs, and compare
results against the original feature set. Only use information that
would be available when making a real prediction.

## Part B: SelectKBest

Feature selection chooses a subset of the original columns.

**What to do:** 1. Choose a suitable scoring function. 2. Choose the
number of features `k`. 3. Fit the selector using training data only. 4.
Transform training and test data using that fitted selector. 5. Train
and evaluate a model. 6. Compare it with the model using all features.

**Why?** Removing less useful inputs can simplify a model and sometimes
improve generalisation.

## Part C: PCA

PCA means Principal Component Analysis. Unlike SelectKBest, PCA does not
simply keep selected original columns. It creates new components that
combine information from the original numerical features.

**What to do:** 1. Prepare and scale numerical features. 2. Fit PCA on
training data only. 3. Choose a number of components or a
variance-retention target. 4. Transform the data. 5. Train a classifier
on the transformed features. 6. Compare performance and the reduced
number of dimensions.

**Why?** PCA can compress information into fewer dimensions. Its
components may be harder to interpret than the original columns.

## Part D: Ensemble learning

An ensemble combines multiple learners. Random Forest is an ensemble of
decision trees. XGBoost is a boosting-based ensemble method.

**What to do:** Train an ensemble, evaluate it using the same split and
metrics, and compare it with earlier models.

**Completion note:** Feature engineering, SelectKBest, PCA, Random
Forest and XGBoost were discussed for Day 4. Final experiment outputs
and a confirmed Day 4 artifact were not available in the project
conversation.

**Day 4 learning:** Feature engineering creates inputs; SelectKBest
selects existing inputs; PCA creates transformed components; ensembles
combine multiple learners.

<h2 style="color: #15803D; margin: 22px 0 6px 0; padding-bottom: 4px; border-bottom: 1px solid #15803D;">DAY 05  |  NEURAL NETWORKS — ANN</h2>
 Artificial Neural Networks (ANN)

### Goal

Understand neural-network basics and apply an ANN to two tasks:
handwritten digit recognition and customer churn prediction.

An ANN contains connected layers of artificial neurons. Each layer
transforms its input and passes it to the next layer.

## Part A: MNIST digit classification

MNIST contains grayscale images of handwritten digits from 0 to 9.

-   Training images: 60,000
-   Testing images: 10,000
-   Image dimensions: 28 × 28
-   Classes: 10

#### What to Do

1.  Load MNIST using TensorFlow/Keras.
2.  Inspect image and label shapes.
3.  Normalise pixel values from 0--255 to 0--1.
4.  Build a network with a `Flatten` layer, Dense hidden layers and a
    10-neuron output layer.
5.  Use ReLU in hidden layers and Softmax in the output layer.
6.  Compile with Adam and sparse categorical cross-entropy.
7.  Train for several epochs and monitor validation performance.
8.  Evaluate on the test set and inspect sample predictions.

### Understand the layers

-   `Flatten`: Converts each 28 × 28 image into a one-dimensional
    vector.
-   `Dense`: Fully connected neural-network layer.
-   `ReLU`: Activation commonly used in hidden layers.
-   `Softmax`: Produces class probabilities for the 10 digits.

#### Recorded Results

  Metric            MNIST ANN

--
  Test Accuracy        97.57%
  Test Loss            0.0840

## Part B: ANN for customer churn

#### What to Do

1.  Return to the Telco dataset.
2.  Keep churn variables separate from MNIST variables. This matters
    because the earlier notebook session reused names such as `X_train`
    and caused data-mixing errors.
3.  Split churn data into training and test sets.
4.  Fit the existing column preprocessing on training data only.
5.  Transform both sets; convert sparse output to dense arrays if
    required.
6.  Build an ANN with an input layer, hidden Dense layers and one output
    neuron.
7.  Use ReLU in hidden layers and Sigmoid in the output layer.
8.  Compile with Adam and binary cross-entropy.
9.  Train with validation data and EarlyStopping.
10. Evaluate using accuracy, precision, recall, F1-score and ROC-AUC.

### MNIST versus churn output

  Item         MNIST                              Churn

- 

--
  Problem      10-class classification            Binary classification
  Output       10 neurons                         1 neuron
  Activation   Softmax                            Sigmoid
  Loss         Sparse categorical cross-entropy   Binary cross-entropy

### Recorded churn ANN result

  Metric           ANN

-- 

--
  Accuracy      79.28%
  Precision     62.20%
  Recall        55.88%
  F1-score      58.87%
  ROC-AUC       83.84%

### Compare SVM and ANN

  Metric        SVM champion      ANN

-- 

-- 

--
  Accuracy            74.38%   79.28%
  Precision           51.15%   62.20%
  Recall              77.27%   55.88%
  F1-score            61.55%   58.87%
  ROC-AUC             82.11%   83.84%

The ANN scored higher in accuracy, precision and ROC-AUC. SVM scored
higher in recall and F1-score. If identifying as many actual churners as
possible is the priority, SVM is stronger on recall. There is no
universally best model; the choice depends on the business objective.

The churn ANN was intended to be saved as `models/churn_ann_day5.keras`;
verify the file exists.

**Day 5 learning:** Understand layers, activations, loss functions,
optimisers, epochs, batches and early stopping. Also learn why output
layers and loss functions change depending on whether a task is binary
or multi-class.

<h2 style="color: #BE185D; margin: 22px 0 6px 0; padding-bottom: 4px; border-bottom: 1px solid #BE185D;">DAY 06  |  COMPUTER VISION — CNN</h2>
 CNN Image Classification

### Goal

Train a Convolutional Neural Network to classify fashion product images
into broad product categories.

A CNN is designed for image data. Convolution filters learn visual
patterns, from simple edges and textures to more complex shapes.

## Part A: Fashion-MNIST exploration

Fashion-MNIST contains 28 × 28 grayscale clothing images, with 60,000
training images and 10,000 test images. It was loaded and inspected
during the Day 6 session.

**Important:** The CNN trained and evaluated in this project session
used the Myntra product images below, not Fashion-MNIST. If a separate
Fashion-MNIST CNN is required by the assignment, that remains a separate
task.

## Part B: Load the Myntra product dataset

Dataset: [Fashion Product Images (Small) 

Kaggle](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)

Extract the dataset into:

``` text
myntradataset/
├── images/
└── styles.csv
```

`styles.csv` contains product metadata such as `id`, `masterCategory`,
`subCategory`, `articleType`, `baseColour`, `season`, `year`, `usage`
and `productDisplayName`.

A CSV parsing error occurred because some rows had inconsistent fields.
It was loaded successfully using the Python parser and skipping
malformed lines:

``` python
products = pd.read_csv(
    DATA_DIR / "styles.csv",
    engine="python",
    on_bad_lines="skip"
)
```

The resulting dataframe had 44,424 rows and 10 columns.

## Part C: Match images and make labels

**What to do:** 1. Build the image path using each product ID. 2. Keep
only records whose image file exists. 3. Use `masterCategory` as the
classification target. 4. Convert category names to integer labels with
`LabelEncoder`. 5. Inspect class counts. 6. Split into training and
testing data using stratification.

Some classes had very few records. A class with only one sample cannot
be split reliably with stratification, so classes with fewer than two
records were filtered out.

### Recorded split

  Item                  Count

--
  Available images     44,418
  Training images      35,534
  Testing images        8,884
  Categories                6

Categories: Accessories, Apparel, Footwear, Free Items, Personal Care
and Sporting Goods.

## Part D: Build the image pipeline

**What to do:** 1. Read each image from its path. 2. Decode it as a
three-channel RGB image. 3. Resize it to 128 × 128 pixels. 4. Scale
pixel values to 0--1. 5. Create TensorFlow datasets for training and
testing. 6. Shuffle the training data. 7. Batch images in groups of 32.
8. Prefetch batches for more efficient input processing.

Key terms: - **Resize:** Makes all images the same dimensions. -
**Normalise:** Scales pixel values to a consistent range. - **Batch:**
Processes a group of images together. - **Shuffle:** Changes the
training order. - **Prefetch:** Prepares later batches while the model
works on the current batch.

## Part E: Data augmentation

The model used: - `RandomFlip("horizontal")` - `RandomRotation(0.1)` -
`RandomZoom(0.1)`

Augmentation creates slightly changed versions of training images. It
helps the model learn patterns that are not dependent on one exact
orientation or framing.

## Part F: Build the CNN

The implemented architecture:

1.  Input: 128 × 128 × 3.
2.  Augmentation layers.
3.  Conv2D with 32 filters.
4.  MaxPooling2D.
5.  Conv2D with 64 filters.
6.  MaxPooling2D.
7.  Conv2D with 128 filters.
8.  MaxPooling2D.
9.  Flatten.
10. Dropout.
11. Dense layer with 128 neurons.
12. Softmax output with 6 neurons.

What each layer does: - **Conv2D:** Learns visual features using
filters. - **MaxPooling2D:** Reduces feature-map dimensions. -
**Flatten:** Converts feature maps to a vector. - **Dropout:** Randomly
disables some units during training to help reduce overfitting. -
**Dense:** Learns combinations of extracted features. - **Softmax:**
Produces probabilities for the six categories.

The model summary showed approximately 3.3 million parameters.

## Part G: Compile and train

The model used: - Optimizer: Adam - Loss: Sparse categorical
cross-entropy - Metric: Accuracy - EarlyStopping: Monitors validation
loss and restores the best weights.

Sparse categorical cross-entropy is appropriate because the labels are
integer class IDs rather than one-hot vectors.

## Part H: Evaluate the CNN

### Recorded test result

  Metric             Score

--
  Test Accuracy     97.81%
  Test Loss         0.0808

### Classification report

  Category           Precision   Recall   F1-score   Support

- 

-- 

-- 

- 

  Accessories             0.96     0.97       0.96     2,255
  Apparel                 0.99     0.99       0.99     4,278
  Footwear                0.99     0.99       0.99     1,844
  Free Items              0.00     0.00       0.00        21
  Personal Care           0.94     0.94       0.94       481
  Sporting Goods          0.60     0.60       0.60         5

### Understand the result

The overall accuracy is high, but the dataset is imbalanced. Apparel has
4,278 test images, while Sporting Goods has only 5 and Free Items has
21. The model performs well on the larger classes but poorly on the rare
classes.

The classification report produced undefined precision warnings because
at least one class had no predicted samples. This is a minority-class
prediction issue, not a failure of the entire model.

The confusion matrix compares actual classes against predicted classes.
Its diagonal entries are correct predictions; off-diagonal entries show
which categories the model confuses.

The CNN was intended to be saved as `models/retail_cnn_day6.keras`;
verify the file exists.

**Day 6 learning:** Understand image loading, resizing, normalisation,
augmentation, CNN layers, model training, classification reports and
confusion matrices.

# 8. Metrics and concepts used throughout the project

--
  Concept                             Simple meaning

-- 

--
  Accuracy                            Fraction of all predictions that
                                      are correct

  Precision                           Of predicted positives, how many
                                      were correct

  Recall                              Of actual positives, how many were
                                      found

  F1-score                            Harmonic balance of precision and
                                      recall

  ROC-AUC                             How well scores separate positive
                                      and negative classes

  Confusion matrix                    Table of actual versus predicted
                                      classes

  Cross-validation                    Repeated train/validation checks
                                      across data folds

  Hyperparameter                      A setting chosen to control model
                                      training

  Data leakage                        Using information from outside the
                                      training process

  Overfitting                         Learning training examples too
                                      specifically

  Underfitting                        Failing to learn important patterns

  Feature engineering                 Creating useful input columns

  Feature selection                   Keeping a subset of existing
                                      columns

  PCA                                 Transforming inputs into fewer
                                      principal components

  Augmentation                        Creating varied training examples
                                      from images

--

## Important rule: prevent data leakage

Fit preprocessing, scaling, feature selection and PCA using training
data only. Then apply the fitted transformation to validation and test
data. Keep the test set for final evaluation rather than repeatedly
tuning against it.

# 9. Day-wise quick checklist

--
  Day                     What you should do      Expected
                                                  learning/output

-- 

-- 

--
  1                       Clean Telco data,       First churn pipeline
                          preprocess, train       
                          Logistic Regression,    
                          evaluate and save       

  2                       Compare Logistic        Champion model selected
                          Regression, Decision    using recall
                          Tree, Random Forest and 
                          SVM using               
                          cross-validation        

  3                       Tune parameters with    Understand model tuning
                          GridSearchCV; inspect   and generalisation
                          bias/variance and       
                          learning curves         

  4                       Create features; try    Understand feature
                          SelectKBest, PCA and    improvement and
                          ensemble models         reduction

  5                       Train ANN on MNIST and  Understand neural
                          churn data; compare ANN networks
                          with SVM                

  6                       Prepare product images, Fashion image
                          augment, train CNN and  classifier
                          inspect classification  
                          report/confusion matrix 

--

# 10. Suggested next improvements

These are future tasks, not completed project results:

1.  Record verified Day 3 tuning scores and save the final tuned model.
2.  Complete Day 4 comparisons and document actual results.
3.  Train a separate Fashion-MNIST CNN if required by the assignment.
4.  Investigate class imbalance in the Myntra dataset and improve
    minority-class evaluation.
5.  Try transfer learning with a pretrained image model.
6.  Expose a saved model through a FastAPI prediction endpoint.
7.  Add tests for prediction and input validation.

<h2 style="color: #15803D; margin: 18px 0 8px 0;">Final project summary</h2>

RetailMind AI moves from a traditional tabular ML pipeline to model
comparison, tuning, feature engineering, ANN and CNN image
classification.

The central lesson is to understand the complete workflow

not just
chase a high accuracy score. Prepare data correctly, avoid leakage,
select meaningful metrics, inspect errors, compare models fairly, and
save reproducible artifacts.

**Main notebook:** `notebooks/train.ipynb`\
**Churn dataset:** `data/Telco-Customer-Churn.csv`\
**Fashion dataset:** `myntradataset/`\
**Model directory:** `models/`

## DOCUMENT NOTES

- This is a learning journal, not a claim that every experiment is production-ready.
- Reported scores are the results recorded during the project work.
- Items marked as unconfirmed should be checked in the notebook or `models/` folder.
- Run notebook cells in order, especially after a kernel restart.

**RetailMind AI**  
*Learn the process. Understand the result. Improve the model.*

# Day 7 – Transfer Learning and Fine-Tuning using VGG16
## Project: RetailMind AI

### 1. Objective

The objective of Day 7 was to improve the fashion image classification model developed on Day 6 by using Transfer Learning with a pretrained VGG16 architecture.

The work focused on:
- Loading pretrained VGG16 weights from ImageNet.
- Freezing the pretrained convolutional layers.
- Adding a custom classification head.
- Training the new classification layers.
- Fine-tuning the top VGG16 block.
- Comparing performance with the Day 6 CNN model.

### 2. Dataset

**Dataset:** Myntra Fashion Product Images

Source: Fashion Product Images Small dataset.

Dataset preparation:
- Loaded product information from `styles.csv`.
- Matched product IDs with available JPG images.
- Removed records with missing images.
- Removed categories with fewer than two records to support stratified splitting.
- Converted `masterCategory` into numerical labels using LabelEncoder.

| Dataset | Images |
|---|---:|
| Total usable images | 44,418 |
| Training images | 35,534 |
| Testing images | 8,884 |
| Categories | 6 |

### 3. Data Preprocessing

Images were resized to 96 × 96 pixels for the final CPU-friendly model configuration.

Preprocessing steps:
1. Read image files using TensorFlow.
2. Decode JPEG images into RGB format.
3. Resize images to 96 × 96.
4. Apply VGG16 `preprocess_input`.
5. Create TensorFlow datasets.
6. Batch and prefetch data for efficient loading.

Batch size: 64 in the final 96 × 96 pipeline.

### 4. Transfer Learning – VGG16

VGG16 is a pretrained convolutional neural network trained on the ImageNet dataset.

The pretrained model was loaded using:

- `weights="imagenet"`
- `include_top=False`
- `input_shape=(96, 96, 3)`

All pretrained VGG16 layers were initially frozen so their existing weights remained unchanged.

### 5. Custom Classification Head

A custom classification head was added on top of VGG16.

Architecture:

1. VGG16 pretrained base
2. GlobalAveragePooling2D
3. Dense layer with 128 neurons and ReLU activation
4. Dropout with rate 0.5
5. Dense output layer with 6 neurons and Softmax activation

The model was compiled using:
- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- Metric: Accuracy

### 6. Initial Training

The classification head was trained while the pretrained VGG16 layers remained frozen.

Training configuration:
- Epochs: 5
- Dataset: Full training dataset
- Validation: Test dataset used as validation data
- Early stopping: Used in the initial training configuration.

**Recorded result from the final 96 × 96 training run:**

| Metric | Result |
|---|---:|
| Training accuracy | 97.48% |
| Validation accuracy | 98.92% |
| Validation loss | 0.0507 |

### 7. Fine-Tuning VGG16

After transfer learning, the top convolutional block of VGG16 was unfrozen.

The `block5` layers were made trainable while the earlier convolutional blocks remained frozen.

Fine-tuning configuration:
- Trainable layers: Block 5 and classification head
- Optimizer: Adam
- Learning rate: 0.00001
- Epochs: 3
- Loss: Sparse Categorical Crossentropy
- Metric: Accuracy

**Fine-tuning results from the recorded run:**

| Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| 1 | 97.01% | 98.46% |
| 2 | 98.20% | 98.62% |
| 3 | 98.70% | 98.91% |

Final validation accuracy after fine-tuning: **98.91%**

### 8. Day 6 vs Day 7 Comparison

| Model | Validation/Test Accuracy |
|---|---:|
| Day 6 – Custom CNN | 97.81% |
| Day 7 – VGG16 Transfer Learning | 97.47% |
| Day 7 – Fine-Tuned VGG16 | 98.91% |

Fine-tuning improved the recorded validation accuracy by 1.44 percentage points compared with the initial VGG16 run.

Compared with the Day 6 CNN, the fine-tuned VGG16 achieved a 1.10 percentage-point higher recorded accuracy.

### 9. Key Learnings

- Understanding transfer learning and pretrained CNN architectures.
- Using ImageNet weights for fashion image classification.
- Freezing pretrained layers during initial training.
- Building a custom classification head.
- Fine-tuning selected convolutional layers.
- Understanding the impact of learning rate on fine-tuning.
- Comparing custom CNN and pretrained CNN performance.
- Reducing image resolution to make training more practical on CPU.

### 10. Conclusion

Day 7 successfully explored Transfer Learning and Fine-Tuning using VGG16 for fashion product classification.

The recorded fine-tuned validation accuracy was 98.91%, compared with 97.81% for the Day 6 custom CNN.

This demonstrated how pretrained architectures can improve image classification performance by reusing learned visual features and adapting them to a specific dataset.

**Note:** The test dataset was used as validation data during training, so these figures should be treated as validation results rather than independent final test performance. The fine-tuned model weights were not saved before the notebook kernel restarted; the recorded accuracy results remain available in the notebook outputs/screenshots.

# Day 9 – Demand Forecasting using LSTM

## 1. Objective

The objective of this task is to build a deep learning model using LSTM (Long Short-Term Memory) to predict future sales based on historical sales data.

We use the Rossmann Store Sales dataset and forecast the next day's total sales using the previous 7 days of sales.

## 2. Dataset Description

**Dataset:** Rossmann Store Sales

**Source:** Kaggle – Rossmann Store Sales Competition

The training dataset contains:

- 1,017,209 rows
- 9 columns

Important columns:

| Column | Description |
|---|---|
| Store | Store identification |
| DayOfWeek | Day of the week |
| Date | Sales date |
| Sales | Daily sales |
| Customers | Number of customers |
| Open | Whether store is open |
| Promo | Promotion indicator |
| StateHoliday | State holiday indicator |
| SchoolHoliday | School holiday indicator |

## 3. Import Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
```

These libraries are used for data processing, visualization, scaling, model creation and evaluation.

## 4. Load Dataset

```python
train = pd.read_csv("../data/rossmann_train.csv")

print(train.shape)
train.head()
```

Output:

```text
(1017209, 9)
```

## 5. Data Preprocessing

Convert the Date column into datetime format and sort the data chronologically.

```python
train["Date"] = pd.to_datetime(train["Date"])

train = train.sort_values(["Store", "Date"])

print(train.dtypes)
print(train.isnull().sum())
```

All columns had zero missing values in the inspected dataset.

## 6. Daily Sales Visualization

Since the objective is to predict total daily sales, sales from all stores are grouped by date.

```python
daily_sales = train.groupby("Date")["Sales"].sum()

plt.figure(figsize=(14, 5))
plt.plot(daily_sales)
plt.title("Daily Total Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()
```

**Observation:**

- Sales fluctuate over time.
- A recurring weekly pattern is visible.
- Sales drop significantly on Sundays because many stores are closed.
- There are occasional high-sales days.

## 7. Feature Scaling

LSTM models generally perform better when numerical inputs are scaled.

We use MinMaxScaler to transform sales values between 0 and 1.

```python
scaler = MinMaxScaler()

sales_scaled = scaler.fit_transform(
    daily_sales.values.reshape(-1, 1)
)

print(sales_scaled.shape)
```

## 8. Creating Time-Series Sequences

We use the previous 7 days to predict sales for the next day.

```python
X = []
y = []

for i in range(7, len(sales_scaled)):
    X.append(sales_scaled[i-7:i])
    y.append(sales_scaled[i])

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)
```

Output:

```text
X shape: (935, 7, 1)
y shape: (935, 1)
```

**Explanation:**

- X contains the previous 7 days of sales.
- y contains the sales value of the next day.
- 935 training samples are created in total.
- 7 represents the time steps.
- 1 represents the input feature.

## 9. Train-Test Split

We split the data chronologically without shuffling.

```python
split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
```

Output:

```text
X_train: (748, 7, 1)
X_test: (187, 7, 1)
y_train: (748, 1)
y_test: (187, 1)
```

We use 80% of the data for training and

# Day 10 -- Seq2Seq & Attention-Based Demand Forecasting

## 1. Objective

Build a Seq2Seq LSTM model with Attention to predict the next 7 days of
sales using the previous 14 days of historical data.

## 2. Dataset Description

**Dataset:** Rossmann Store Sales (Kaggle)

-   Original rows: 1,017,209
-   Columns: 9
-   Daily aggregated records: 942

Important columns: Store, Date, Sales, Customers, Promo and holiday
indicators.

## 3. Data Preprocessing

``` python
train = pd.read_csv("../data/rossmann_train.csv")
train["Date"] = pd.to_datetime(train["Date"])
train = train.sort_values(["Store", "Date"])
daily_sales = train.groupby("Date")["Sales"].sum()
```

Sales from all stores are aggregated by date.

## 4. Feature Scaling

``` python
scaler = MinMaxScaler()
sales_scaled = scaler.fit_transform(daily_sales.values.reshape(-1, 1))
```

MinMaxScaler converts sales values between 0 and 1.

## 5. Creating Sequences

**Input:** Previous 14 days\
**Output:** Next 7 days

``` python
X = []
y = []
input_days = 14
output_days = 7

for i in range(input_days, len(sales_scaled) - output_days + 1):
    X.append(sales_scaled[i-input_days:i])
    y.append(sales_scaled[i:i+output_days])

X = np.array(X)
y = np.array(y)
```

## 6. Train-Test Split

``` python
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
```

Chronological split: 80% training and 20% testing.

## 7. Build Seq2Seq Attention Model

-   **Encoder:** Learns historical sales patterns using LSTM(64).
-   **Decoder:** Generates future representations for 7 days.
-   **Attention:** Helps the Decoder focus on historical information.

``` python
encoder_inputs = Input(shape=(14, 1))
encoder_lstm = LSTM(64, return_sequences=True, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(encoder_inputs)

decoder_inputs = RepeatVector(7)(state_h)
decoder_lstm = LSTM(64, return_sequences=True)
decoder_outputs = decoder_lstm(
    decoder_inputs,
    initial_state=[state_h, state_c]
)

attention = Attention()
context = attention([decoder_outputs, encoder_outputs])
combined = Concatenate(axis=-1)([decoder_outputs, context])
outputs = TimeDistributed(Dense(1))(combined)

model = Model(encoder_inputs, outputs)
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
```

## 8. Model Training

``` python
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.1
)
```

## 9. Evaluation Results

  Metric                       Result
  -------------------- --------------
  Test Loss                   0.04324
  Test MAE (scaled)           0.16029
  MAE (actual sales)     2,488,759.59
  RMSE                   3,228,639.01

## 10. Predictions and Attention Visualization

The model predicts 7 future days.

``` python
predictions = model.predict(X_test)
predictions_actual = scaler.inverse_transform(
    predictions.reshape(-1, 1)
).reshape(-1, 7)

actual_values = scaler.inverse_transform(
    y_test.reshape(-1, 1)
).reshape(-1, 7)
```

Attention weights were visualized using a heatmap to understand how the
model distributes attention across the previous 14 days.

**Observation:** Predictions were smoother than actual sales and
struggled with sudden peaks and drops.

## 11. Save Model

``` python
model.save("../models/rossmann_seq2seq_attention_day10.keras")
joblib.dump(scaler, "../models/rossmann_seq2seq_scaler_day10.pkl")
```

## 12. Conclusion

Successfully developed a Seq2Seq LSTM model with Attention for 7-day
demand forecasting.

**Learnings:** - Sequence-to-Sequence architecture - Encoder and Decoder
LSTM - Attention mechanism - Multi-step forecasting - Attention heatmap
visualization - Model evaluation using MAE and RMSE

**Final Learning:** Seq2Seq with Attention helps forecast multiple
future time steps by learning historical patterns and focusing on
relevant past information.
# Day 11 — VAE-Based Product Image Generation

## Objective
Train a Variational Autoencoder (VAE) to generate synthetic product images, inspect image diversity, and check how an existing CNN classifies the generated samples.

## Dataset
- Source: Myntra `styles.csv` and product images
- Selected category: Apparel
- Training subset: 2,000 images
- Image size: 64 × 64 RGB
- Pixel values normalized to [0, 1]
- Note: Apparel was selected for a manageable VAE experiment. It is not one of the underrepresented categories.

## VAE Architecture
- Encoder: two Conv2D layers with 32 and 64 filters, followed by Flatten and Dense layers for `z_mean` and `z_log_var`
- Latent dimension: 128
- Sampling: reparameterization using random noise
- Decoder: Dense + Reshape followed by three Conv2DTranspose layers
- Output: 64 × 64 × 3 with sigmoid activation

## Training
- Optimizer: Adam
- Epochs: 20
- Batch size: 32
- Training loss decreased overall from approximately 1,720 to 1,083.
- Loss fluctuated during training but showed an overall downward trend.

## Generated Images and Reconstruction
- Generated 25 images from randomly sampled latent vectors.
- Generated samples showed different colours and shapes, with no obvious mode collapse in the inspected grid.
- Original-versus-reconstructed comparisons showed that broad clothing shapes and colours were sometimes preserved.
- Images were noticeably blurry and fine details were lost.

## Existing CNN Check
The Day 6 CNN expected input shape `(128, 128, 3)` and produced 6 output classes. The 25 VAE images were resized to 128 × 128 and passed through the saved CNN.

Verified class mapping:
| Index | Category |
|---:|---|
| 0 | Accessories |
| 1 | Apparel |
| 2 | Footwear |
| 3 | Free Items |
| 4 | Personal Care |
| 5 | Sporting Goods |

CNN predictions for the 25 generated images:
| Predicted category | Count |
|---|---:|
| Accessories | 7 |
| Apparel | 15 |
| Footwear | 0 |
| Free Items | 0 |
| Personal Care | 3 |
| Sporting Goods | 0 |

Thus, 15/25 (60%) were classified as Apparel by the existing CNN. This is a prediction consistency check, **not** a measured accuracy score.

## Limitations and Conclusion
- The VAE generated visually varied but blurry images.
- The experiment used Apparel images, not the minority categories Free Items or Sporting Goods.
- Therefore, these synthetic images must not be relabelled as minority-class samples.
- Per-class accuracy improvement has **not** been measured. That would require training or fine-tuning a classifier with correctly labelled synthetic data and evaluating it against the same untouched test set.
- No claim of minority-class improvement is made from the current experiment.

The experiment demonstrates a basic VAE image-generation workflow, reconstruction, visual diversity inspection, and inference using an existing CNN.
# Day 12 — NLP & Classical Text Processing

## Overview
This increment builds a classical NLP sentiment-analysis baseline for Amazon product reviews. It cleans review text, converts text into TF-IDF features, trains two classifiers, evaluates their predictions, and saves the reusable model components.

## Dataset
- Dataset: Amazon Polarity (`fancyzhx/amazon_polarity`)
- Fields used: `content` (review text) and `label` (sentiment)
- Labels: `0` = Negative, `1` = Positive
- Sample plan: 40,000 training reviews and 10,000 testing reviews, sampled from the dataset's separate train and test splits.
- The sampling code was designed to take equal numbers of positive and negative examples from each split.

## Tools and Libraries
- Python
- Pandas and NumPy
- NLTK for tokenization and stopword removal
- Scikit-learn for TF-IDF, Logistic Regression, Linear SVM, and evaluation
- Joblib for saving model artifacts
- Hugging Face `datasets` for loading the dataset

## Workflow
1. Load the Amazon Polarity dataset.
2. Select training and testing samples while preserving the original split.
3. Clean reviews by lowercasing, removing URLs and non-letter characters, tokenizing, and removing English stopwords and short tokens.
4. Convert cleaned text into sparse TF-IDF features using up to 20,000 features and unigrams/bigrams.
5. Train Logistic Regression and Linear SVM classifiers.
6. Compare accuracy and classification reports.
7. Select the higher-accuracy model and display its confusion matrix.
8. Inspect the strongest positive and negative model coefficients.
9. Test custom reviews with the selected classifier.
10. Save the vectorizer, classifier, and stopword set.

## Saved Artifacts
The notebook saves these files in `../models/`:
- `day12_tfidf.pkl`
- `day12_sentiment_model.pkl`
- `day12_stopwords.pkl`

## Run
1. Open `notebooks/day12_NLP_Classical.ipynb`.
2. Ensure the required packages are installed in the notebook's active Python environment.
3. Run the notebook cells in order.
4. The first dataset load requires an internet connection; Hugging Face caches the dataset for reuse.
5. After training, the saved artifacts can be loaded with `joblib.load()`.

## Results
Add the actual notebook outputs here after execution:
- Logistic Regression accuracy: not recorded
- Linear SVM accuracy: not recorded
- Selected model: not recorded
- Confusion matrix: not recorded

## Limitations
- This is binary overall sentiment classification (positive/negative).
- It does not perform aspect-based sentiment analysis (for example, separate sentiment for battery, camera, or delivery).
- The informative terms are model coefficients, not proof of product-level causes or customer priorities.
- No numerical performance result is claimed because the final notebook metrics were not provided when this README was prepared.

# Day 13 - Fine-Tuning BERT for Review Sentiment

## Overview
This increment fine-tunes a pretrained BERT model to classify Amazon product reviews as positive or negative. It extends Day 12's TF-IDF and linear-model experiments with contextual text representations.

## Dataset and Configuration
- Dataset: the Amazon Polarity dataset saved locally by Day 12 in `data/amazon_polarity/`
- Labels: `0` = Negative, `1` = Positive
- Training sample: 8,000 reviews selected from the dataset's training split
- Test sample: 2,000 reviews selected from the separate test split
- Model: `bert-base-uncased` with a two-class classification head
- Fine-tuning: 2 epochs, maximum sequence length 128, batch size 8
- Sampling uses seed 42. The BERT tokenizer handles the original review text; Day 12's stopword removal and text cleaning are not applied.

## Workflow
1. Load the locally saved Day 12 dataset, keeping its train and test splits separate.
2. Tokenize reviews with the pretrained BERT tokenizer.
3. Fine-tune BERT on the training sample.
4. Evaluate accuracy, per-class precision/recall/F1, and the confusion matrix on the held-out test sample.
5. Try example reviews and save the fine-tuned model, tokenizer, and metrics.

## Requirements and Run
1. Install the project dependencies from `requirements.txt` in the notebook's active Python environment.
2. Open `notebooks/day13_BERT.ipynb` and run the cells in order.
3. The dataset must already be saved at `data/amazon_polarity/` by Day 12. The first model load requires internet access to download pretrained BERT weights.
4. A GPU is recommended; fine-tuning on CPU may take a long time.

## Saved Artifacts
After running the notebook, the model and tokenizer are saved under `models/day13_bert_sentiment/`, along with `metrics.json`.

## Results
The notebook has not yet been run to completion, so no measured result is claimed:
- BERT test accuracy: not recorded
- Classification report: not recorded
- Confusion matrix: not recorded

## Limitations
- This increment trains on 8,000 reviews and evaluates on 2,000, so its score is not a direct apples-to-apples comparison with Day 12's larger 40,000/10,000 sample plan.
- It performs binary overall sentiment classification, not aspect-based sentiment analysis.
- Results depend on the sampled data, training environment, and downloaded pretrained model.

# Day 14 - LLM Apps: Review Summaries and Support Chatbot

## Overview
This increment adds a review summarizer and a context-grounded support chatbot. Hugging Face Transformers summarizes a reproducible sample of Amazon reviews. The chatbot uses the OpenAI API with supplied product/policy text and review summaries, and is instructed not to invent missing facts.

## Data and Context
- Reviews: local Amazon Polarity dataset saved during Day 12 at `data/amazon_polarity/`
- Review sample: 20 training reviews selected with seed 42
- Important: Amazon Polarity provides review text, not product catalog records. The generated summaries describe a sample of reviews and are not verified product-specific summaries.
- The notebook contains clearly labeled demo product/policy text. Replace it with approved RetailMind catalog and policy data before customer use.

## Workflow
1. Load a reproducible sample of reviews from the saved dataset.
2. Summarize batches of reviews with the Hugging Face `sshleifer/distilbart-cnn-12-6` summarization model.
3. Configure the chatbot with editable product/policy context and the review summaries.
4. Send user questions to the OpenAI Responses API and retain conversation history across turns.
5. Save review summaries and non-secret run information.

## Requirements and Run
1. Install the project dependencies from `requirements.txt` in the notebook's active Python environment.
2. Open `notebooks/day14_LLM_Summaries_Chatbot.ipynb` and run the cells in order.
3. Day 12 must have saved `data/amazon_polarity/`.
4. The first summarizer run downloads model weights from Hugging Face. The chatbot requires internet access and a valid `OPENAI_API_KEY`; enter it privately when prompted or set it in the environment beforehand.
5. OpenAI API usage may incur charges. The notebook does not store the API key.

## Saved Artifacts
After running the notebook, `models/day14_llm_assistant/` contains:
- `review_summaries.csv`
- `run_info.json` (contains configuration only; no API key)

The LLM is called through the API and is not fine-tuned or saved locally.

## Results
The notebook has not yet been run, so no generated summaries or chatbot responses are reported here.

## Limitations and Responsible Use
- Review summaries use only 20 sampled reviews and may omit themes or misrepresent individual opinions. Review them before sharing.
- Product and policy information is demo text until replaced with approved, current business data.
- The assistant can still make mistakes; verify policy-sensitive answers and direct uncertain cases to official support.
- Do not send personal or sensitive customer information to an external API unless the required privacy and security approvals are in place.

# Day 15 - Diffusion: Retail Marketing Imagery

## Overview
This increment adds an on-demand marketing-image concept generator using a pretrained Stable Diffusion model from Hugging Face Diffusers. It builds prompts from the existing Myntra product metadata, generates images, and saves each image with its prompt and generation settings.

## Data and Configuration
- Metadata: `myntradataset/styles.csv`
- The metadata CSV has malformed rows; the notebook uses Pandas' Python parser and skips malformed rows before matching image IDs.
- Product images: `myntradataset/images/` (used to verify catalog rows have matching image IDs; source images are not passed into the text-to-image model)
- Model: `runwayml/stable-diffusion-v1-5`
- Product prompts use gender, category, article type, colour, season, and usage, plus editable campaign style and setting.
- Negative prompt discourages text, logos, watermarks, and common visual defects.
- The notebook selects up to 3 matching products with seed 15 and generates 512x512 images using 20 inference steps and guidance scale 7.0.

## Workflow
1. Load product metadata and keep rows whose corresponding product JPEG exists.
2. Select a reproducible sample and create prompts from available metadata fields.
3. Load the pretrained Diffusers pipeline and generate one image per selected product.
4. Save generated images and a CSV prompt/settings index.
5. Review and approve generated assets before any campaign use.

## Requirements and Run
1. Install the project dependencies from `requirements.txt` in the notebook's active Python environment.
2. Open `notebooks/day15_Diffusion_Marketing_Images.ipynb` and run the cells in order.
3. The first run downloads Stable Diffusion weights from Hugging Face and requires internet access. If the model page requires access approval or authentication, follow its current terms and configure access privately.
4. A CUDA GPU is strongly recommended. CPU generation can be very slow.

## Saved Artifacts
After running the notebook, `data/day15_marketing_images/` contains generated PNG files and `generation_index.csv`, which records product IDs, prompts, seeds, model name, dimensions, inference steps, and guidance scale.

## Results
The notebook has not yet been run, so no generated image or quality result is claimed.

## Limitations and Responsible Use
- These are AI-generated creative concepts, not verified product photography. The model may change product shape, colour, material, or other details.
- Product metadata prompts do not guarantee faithful reproduction of the actual item. Confirm accuracy and brand consistency with a human reviewer before publication.
- Review the model's current license and usage conditions, and check generated assets against applicable brand, advertising, and platform policies.
- Keep any generated image labeled and traceable as synthetic content.

# Day 16 - Image Variations and Promo Clip

## Overview
This increment builds on Day 15 by using an existing catalog image as the starting point for three AI-generated variations. It then blends the images into a short animated GIF for campaign review.

## Data and Configuration
- Metadata and source images: `myntradataset/styles.csv` and matching JPEGs in `myntradataset/images/`
- Model: `runwayml/stable-diffusion-v1-5` through Hugging Face Diffusers' image-to-image pipeline
- A reproducible product is selected with seed 16. The notebook compares three paired strength and guidance settings: faithful, balanced, and creative.
- The source image is fitted on a neutral square background so the product is not cropped.

## Workflow
1. Select one catalog product that has a matching image.
2. Build a simple campaign prompt from its colour and category metadata.
3. Generate three image variations with different strength and guidance settings.
4. Blend the source and variations into a short animated GIF.
5. Compare the results and select an asset only after human review.

## Requirements and Run
1. Install the project dependencies from `requirements.txt` in the notebook's active Python environment.
2. Open `notebooks/day16_Image_Variations_Video.ipynb` and run the cells in order.
3. The first run downloads Stable Diffusion weights from Hugging Face and requires internet access. Follow the model's current access terms and configure authentication privately if required.
4. A CUDA GPU is recommended. CPU generation can be very slow.

## Saved Artifacts
After running the notebook, `data/day16_creative_assets/` contains three variation PNGs, a `product_<id>_promo.gif` preview, and `variation_index.csv` with each variation's settings and file path.

## Limitations and Responsible Use
- These generated images are concepts, not verified product photography. The model may change product details despite using a catalog image as input.
- The GIF is a simple animated preview, not a finished production video.
- Review product accuracy, brand consistency, licensing, and applicable advertising policies before using any asset. The notebook does not automatically choose or publish a variation.
