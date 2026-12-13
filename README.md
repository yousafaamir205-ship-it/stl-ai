# C++17 AI Implementation Libraries (50 Modules)

A collection of 50 self-contained, header-only C++17 libraries covering core tensor math, automatic differentiation, neural network layers, classical machine learning, NLP/LLM utilities, reinforcement learning, search, vector indexing, quantization, and evolutionary computation.

All `.hpp` headers use standard C++17 STL only and contain no comments.

## Library Index

### 1. Core Math, Tensors & Autodiff
1. [tensor_core](tensor_core/README.md) — N-dimensional tensor, strides, broadcasting, matmul, reductions
2. [autograd_engine](autograd_engine/README.md) — Reverse-mode computation graph & MLP helper
3. [matrix_ops](matrix_ops/README.md) — Dense linear algebra, LU, QR, Cholesky, Jacobi eigen, solve
4. [sparse_matrix](sparse_matrix/README.md) — COO & CSR sparse matrices, SpMV, SpMM, transpose
5. [activation_functions](activation_functions/README.md) — Sigmoid, Tanh, ReLU, GELU, SiLU, Mish, Softmax + derivatives
6. [loss_functions](loss_functions/README.md) — MSE, MAE, Huber, BCE, Cross-Entropy, KL, Hinge, Focal + grads
7. [random_distributions](random_distributions/README.md) — Seeded PRNG, Uniform, Normal, Dirichlet, Xavier/He sampling

### 2. Neural Network Layers, Optimizers & Transformers
8. [dense_layer](dense_layer/README.md) — Batched fully connected linear layer with forward & backward pass
9. [conv2d_layer](conv2d_layer/README.md) — 2D convolution on NCHW tensors with stride, padding & backprop
10. [pooling_layers](pooling_layers/README.md) — MaxPool2D, AvgPool2D, GlobalAvgPool2D with backprop
11. [normalization_layers](normalization_layers/README.md) — BatchNorm1D, LayerNorm, RMSNorm with forward & backward
12. [dropout_regularization](dropout_regularization/README.md) — Inverted Dropout, SpatialDropout2D, L1/L2 penalties
13. [optimizers](optimizers/README.md) — SGD (Momentum/Nesterov), AdaGrad, RMSprop, Adam, AdamW, Lion
14. [lr_schedulers](lr_schedulers/README.md) — StepLR, MultiStepLR, Exponential, Cosine, Warmup, Plateau
15. [weight_initializers](weight_initializers/README.md) — Xavier, He, LeCun, Uniform, Normal, Orthogonal
16. [rnn_cell](rnn_cell/README.md) — VanillaRNNCell, LSTMCell, GRUCell with BPTT
17. [attention_mechanism](attention_mechanism/README.md) — Scaled Dot-Product, Multi-Head Attention, Sinusoidal & RoPE
18. [transformer_block](transformer_block/README.md) — Pre-LN Transformer Encoder & Decoder blocks

### 3. Classical Machine Learning
19. [linear_regression](linear_regression/README.md) — OLS, Ridge, Lasso (coordinate descent)
20. [logistic_regression](logistic_regression/README.md) — Binary Logistic & Multinomial Softmax Regression
21. [decision_tree](decision_tree/README.md) — CART Classifier (Gini/Entropy) & Regressor (MSE)
22. [random_forest](random_forest/README.md) — Bagging ensemble Classifier & Regressor
23. [gradient_boosting](gradient_boosting/README.md) — Gradient Boosted Decision Trees (GBDT)
24. [svm_classifier](svm_classifier/README.md) — Linear, RBF, and Polynomial Kernel SVC via SMO
25. [knn_search](knn_search/README.md) — KD-Tree index, KNN Classifier & Regressor
26. [naive_bayes](naive_bayes/README.md) — Gaussian, Multinomial, and Bernoulli Naive Bayes
27. [kmeans_clustering](kmeans_clustering/README.md) — K-Means with K-Means++ initialization
28. [dbscan_clustering](dbscan_clustering/README.md) — Density-based clustering (Euclidean/Manhattan/Cosine)
29. [gaussian_mixture](gaussian_mixture/README.md) — Gaussian Mixture Model via EM with AIC/BIC

### 4. Dimensionality Reduction, Metrics & Data Processing
30. [pca_decomposition](pca_decomposition/README.md) — PCA via covariance & Jacobi eigendecomposition
31. [data_scaler](data_scaler/README.md) — StandardScaler, MinMaxScaler, RobustScaler, Encoders
32. [model_metrics](model_metrics/README.md) — Accuracy, Precision, Recall, F1, ROC-AUC, R2, RMSE
33. [cross_validation](cross_validation/README.md) — Train-test split, K-Fold, Stratified K-Fold
34. [replay_buffer](replay_buffer/README.md) — Circular & SumTree Prioritized Experience Replay
35. [dataset_loader](dataset_loader/README.md) — CSV parser & Mini-batch DataLoader

### 5. Natural Language Processing & LLM Utilities
36. [bpe_tokenizer](bpe_tokenizer/README.md) — Byte-Pair Encoding trainer, encoder, decoder
37. [word_embeddings](word_embeddings/README.md) — Word2Vec Skip-Gram with Negative Sampling
38. [tfidf_vectorizer](tfidf_vectorizer/README.md) — N-gram TF-IDF vectorizer & cosine search
39. [text_generation_sampler](text_generation_sampler/README.md) — Greedy, Temperature, Top-K, Top-P, Repetition Penalty
40. [beam_search](beam_search/README.md) — Length-normalized Beam Search decoder
41. [kv_cache](kv_cache/README.md) — Multi-layer autoregressive Transformer KV Cache

### 6. Search, Planning & Reinforcement Learning
42. [q_learning](q_learning/README.md) — Tabular Q-Learning & SARSA agents
43. [dqn_agent](dqn_agent/README.md) — Deep Q-Network with policy/target MLPs
44. [policy_gradient](policy_gradient/README.md) — REINFORCE & Advantage Actor-Critic (A2C)
45. [mcts_planner](mcts_planner/README.md) — Generic Monte Carlo Tree Search with UCT
46. [astar_pathfinder](astar_pathfinder/README.md) — A* and Dijkstra on 2D grids & weighted graphs
47. [multi_armed_bandit](multi_armed_bandit/README.md) — Epsilon-Greedy, UCB1, Thompson Sampling, Boltzmann

### 7. Vector Search, Quantization & Evolutionary AI
48. [vector_index](vector_index/README.md) — Flat & LSH/bucketed vector similarity search
49. [quantization_ops](quantization_ops/README.md) — Symmetric/Asymmetric INT8, packed INT4, quantized matmul
50. [genetic_algorithm](genetic_algorithm/README.md) — Real & binary genetic evolutionary optimizer
