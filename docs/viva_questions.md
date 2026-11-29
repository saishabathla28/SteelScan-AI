# SteelScan AI viva preparation

**1. What is artificial intelligence?**

AI is the broad field of designing systems to perform tasks that usually require human reasoning, perception or decision-making.

**2. What is machine learning?**

Machine learning fits patterns from examples and applies those patterns to new inputs.

**3. What is deep learning?**

Deep learning uses neural networks with multiple layers to learn useful representations of inputs.

**4. What makes this supervised learning?**

Each training image comes with a crack or non-defective label used to compute the loss.

**5. Why is this binary classification?**

The model chooses between two image-level classes.

**6. What is a neural network layer?**

A layer transforms an input tensor into a new tensor using a defined operation and sometimes learned parameters.

**7. What is a CNN?**

A convolutional neural network uses shared spatial filters to extract local image patterns.

**8. What is convolution in this project?**

A learned kernel slides across the image or feature map and produces a weighted response at each position.

**9. What is a filter?**

A filter is a set of weights trained to respond to a spatial pattern, such as an edge or a texture.

**10. What is a feature map?**

A feature map is the spatial grid of responses to one filter.

**11. What is padding?**

Padding adds border values so filters can operate near edges. The convolutions use same padding.

**12. What is stride?**

Stride is the distance between successive filter positions. The first convolution uses stride two to reduce computation.

**13. What is max pooling?**

Max pooling retains the largest activation in each local window and reduces spatial dimensions.

**14. What is global average pooling?**

It averages each entire feature map into one value, reducing the number of dense-layer weights.

**15. Why use ReLU?**

ReLU sets negative inputs to zero and keeps positive inputs. It adds nonlinearity so the network can represent more complex patterns.

**16. What does sigmoid do?**

It converts the final logit to a score between zero and one.

**17. What is a logit?**

The logit is the model output before sigmoid. Grad-CAM uses the signed logit score for the chosen class.

**18. What does batch normalization do?**

It rescales intermediate activations using batch statistics during training and learned running statistics during inference.

**19. What is forward propagation?**

The model transforms a batch through its layers and produces predictions and a loss.

**20. What is backpropagation?**

The chain rule computes gradients showing how a loss changes with each trainable weight.

**21. What does an optimizer do?**

An optimizer uses those gradients to update weights and reduce the training objective.

**22. Why use Adam?**

Adam adapts update sizes per parameter using moving estimates of the gradient and its square.

**23. What is binary cross-entropy?**

It penalizes predicted scores that assign low probability to the true binary label.

**24. What is an epoch?**

An epoch is one pass over the training examples.

**25. What is a batch size?**

It is the number of input images in one training update. Smaller batches use less memory.

**26. What is a learning rate?**

It controls the scale of optimizer updates. A large rate can destabilize training and a small rate can slow it.

**27. What is overfitting?**

A model overfits when it learns training-specific patterns and performs worse on independent validation data.

**28. What is underfitting?**

A model underfits when it fails to learn enough of the useful structure even in the training examples.

**29. What does dropout do?**

Dropout randomly zeros a fraction of activations during training to discourage reliance on particular units.

**30. What is augmentation?**

Augmentation creates plausible input variations through flipping, rotation, zoom and small brightness changes.

**31. Why leave validation and test images unaugmented?**

They should measure behavior under the same deterministic preparation used for an uploaded image.

**32. What is data leakage here?**

It can occur if two views of one physical component or identical pixels appear in multiple splits.

**33. How do you avoid component leakage?**

The manifest assigns each view a component ID, and the splitter assigns whole components at once.

**34. What does stratification preserve?**

It approximately preserves the label proportions of physical components across splits.

**35. Why letterbox before normalization?**

Letterboxing preserves geometry while creating a square tensor. Normalization then scales RGB values to [0, 1].

**36. Why weight the training loss by class?**

Inverse frequency weights reduce the influence of class imbalance on the training objective.

**37. Why is validation distinct from test data?**

Validation chooses the checkpoint. The held-out test split measures the selected checkpoint afterward.

**38. What is accuracy?**

Accuracy is the fraction of all held-out images classified correctly.

**39. What is precision?**

Crack precision is TP divided by TP + FP. It measures how many predicted cracks are actual cracks.

**40. What is recall?**

Crack recall is TP divided by TP + FN. It measures how many actual cracks were detected.

**41. What is F1?**

F1 is the harmonic mean of precision and recall. It falls when either of them is low.

**42. What is a false negative?**

It is an actual crack image predicted as no crack. The false-negative rate is FN divided by FN + TP.

**43. What are ROC and AUC?**

ROC plots recall against the false-positive rate across thresholds. AUC summarizes ranking discrimination.

**44. What does Grad-CAM visualize?**

It highlights regions of the last convolutional features that support the selected class score.

**45. How does Grad-CAM compute weights?**

It averages each channel's score gradient across spatial positions and uses the result to weight that feature map.

**46. Can Grad-CAM measure a crack?**

Its coarse activation map supports interpretation. Pixel measurements require a validated segmentation or measurement procedure.

**47. How does manual review work?**

The model first predicts a class at P(crack) = 0.5. The app flags that prediction if its class score is below the selected minimum confidence.

**48. Does a confidence of 90% mean 90 out of 100 similar results are right?**

That interpretation requires calibration measured on representative data. The display reports the raw predicted-class score.

**49. Why avoid assigning NEU defect classes to healthy?**

Its other defect classes still represent damaged steel. The selected binary source has an explicit non-defective class.

**50. What is the biggest dataset limitation?**

The public source leaves the alloy unspecified and uses backlit components. A test on production steel plate imagery is still required.

**51. What does checkpointing save?**

The best .keras checkpoint is the epoch with the lowest validation loss.

**52. What is stored in SQLite?**

It stores ID, filename, UTC time, prediction, review status, confidence and elapsed milliseconds. Image pixels are excluded.

## Code walkthrough

- `app.py` — Streamlit entry point. Registers six pages, applies CSS and starts navigation.
- `config.py` — Defines project-relative paths, class order, seed 321, default size 224 and decision threshold 0.5.
- `src/organize.py` — organize builds a manifest from explicit class folders and a reviewed component-capture pattern.
- `src/dataset.py` — prepare validates files, computes decoded-pixel hashes, splits components and emits an audit, chart and split manifest. load_splits returns the prepared paths, image size and manifest hash.
- `src/preprocessing.py` — read_rgb decodes and converts to RGB. resize returns a letterboxed image and bounds. model_input normalizes uploads. image_dataset batches normalized prepared PNGs.
- `src/model.py` — build_model accepts size, learning rate and seed. It defines augmentation, convolution blocks, the logit and sigmoid.
- `src/train.py` — train accepts epochs, batch size and learning rate. It computes class weights, fits the model and saves the checkpoint and learning history.
- `src/evaluate.py` — evaluate runs the held-out test split, builds predictions and saves metrics and plots. show_examples prioritizes missed cracks in the incorrect examples.
- `src/predict.py` — load_model loads a checkpoint without training state. decision applies binary and triage thresholds. inspect prepares an image and times inference.
- `src/gradcam.py` — explain_image obtains gradients and maps the heatmap back to the original image. colorize and overlay render the display.
- `src/database.py` — add_many commits a batch in one transaction. history queries timestamps and predictions. delete removes only selected IDs.
- `src/utils.py` — file_hash fingerprints the model and split. write_json and read_json save and read run provenance.
- `pages_ui/common.py` — Shared model loading, evaluation checks, uploads, metrics and spreadsheet-safe CSV output.
- `pages_ui/overview.py` — Dashboard metrics and activity, navigation shortcut, and About the Model.
- `pages_ui/inspections.py` — Single and batch inspection views, manual-review controls, export and history management.
- `pages_ui/analytics.py` — Loads evaluation figures, classification report, false-negative measures and CNN summary.
- `notebooks/exploration.ipynb` — Explores the prepared distributions, audits group isolation and displays generated plots.
- `tests/test_core.py`, `tests/test_dataset.py` and `tests/test_tensorflow.py` — Exercise decoding, preprocessing, decisions, missing checkpoints, database transactions and the TensorFlow checkpoint/Grad-CAM path.

## Demonstration order

Show the group split first, then the model and error report. Inspect two held-out examples, adjust heatmap opacity, run a batch and export the history. State the source material and capture limitations before discussing deployment.
