BRAIN TUMOR MRI CLASSIFICATION USING A CUSTOM CNN (PyTorch)
===========================================================

Four-class classification of 2D brain MRI images (glioma, meningioma,
notumor, pituitary) using BrainTumorCNN, a 5-block CNN trained from scratch
with no pretrained weights.

Test accuracy: 94.25% (1,508 of 1,600) | Macro F1: 0.9410
Note: this split was also used to select the checkpoint. See EVALUATION.

DISCLAIMER: For educational and research use only. This is not a diagnostic
tool. Do not use it to diagnose, screen or treat any medical condition.


1. DATASET
----------
Brain Tumor MRI Dataset (Kaggle, masoudnickparvar)
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

7,200 images: 5,600 training, 1,600 testing (400 per class).

The dataset is not included in the repository. Place it as follows:

  dataset/
    training/  glioma/ meningioma/ notumor/ pituitary/
    testing/   glioma/ meningioma/ notumor/ pituitary/

kagglehub downloads to its own cache, so copy the folders into dataset/ or
update the paths in the scripts under src/.


2. PREPROCESSING
----------------
- Convert to 3-channel RGB and resize to 224 x 224
- Training only: horizontal flip (p=0.5), rotation (up to 10 degrees)
- Convert to tensor and normalize
    mean = [0.1840, 0.1840, 0.1840]
    std  = [0.1978, 0.1979, 0.1979]


3. ARCHITECTURE
---------------
Input: 3 x 224 x 224

5 convolutional blocks with 32, 64, 128, 256 and 512 channels. Each block:
  2 x (3x3 Conv -> BatchNorm -> ReLU) -> 2x2 MaxPool
Final feature map: 512 x 7 x 7

Head:
  AdaptiveAvgPool(1,1) -> Flatten -> Linear(512,128) -> BatchNorm1d
  -> ReLU -> Dropout -> Linear(128,4)


4. TRAINING
-----------
Optimizer     Adam (lr=1e-3, weight_decay=1e-4)
Loss          CrossEntropyLoss (label_smoothing=0.05)
Scheduler     ReduceLROnPlateau
Epochs        25
Checkpoint    Best weights saved to models/best_cnn.pth


5. EVALUATION
-------------
Class         Precision   Recall    F1       Correct / Total
glioma        0.9969      0.8025    0.8892   321 / 400
meningioma    0.9173      0.9700    0.9429   388 / 400
notumor       0.8969      1.0000    0.9456   400 / 400
pituitary     0.9756      0.9975    0.9864   399 / 400
Macro avg     0.9466      0.9425    0.9410   1508 / 1600

Earlier iterations reached 91.13% and 91.38%. The final model added a fifth
block, a 128-unit hidden layer, rotation augmentation and label smoothing.
These changes were not ablated, so their individual effects are unknown.

Glioma is the weakest class: its 79 missed scans make up most of the 92
errors.

Important caveat: there is no separate validation set. The test split drives
learning-rate scheduling and best-checkpoint selection, so 94.25% is likely
an optimistic estimate of performance on unseen data.


6. SETUP (Windows PowerShell)
-----------------------------
Developed on Windows 11, Python 3.14.11, PyTorch 2.15.0+cu132,
torchvision 0.29.2+cu132, RTX 3060 Laptop GPU. CPU also works, but slower.

  git clone <GITHUB_REPOSITORY_URL>
  cd <REPOSITORY_FOLDER>
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  pip install -r requirements.txt

Then install PyTorch and torchvision using the selector at
https://pytorch.org/get-started/locally/

Check the installation:
  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

If activation is blocked, run this first:
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass


7. USAGE (from the project root)
--------------------------------
Train:            python -m src.train
Evaluate:         python -m src.evaluate
Predict:          python -m src.predict "dataset\testing\glioma\Te-gl_10.jpg"
Error analysis:   python -m src.find_errors

Train first if models/best_cnn.pth does not exist.


8. PROJECT STRUCTURE
--------------------
  models/best_cnn.pth          Saved checkpoint
  results/
    classification_report.txt  Per-class metrics
    confusion_matrix.png       Confusion matrix
    misclassified_list.txt     Misclassified samples and confidences
    trai result.png            Training/evaluation plot
  src/
    dataset.py                 Dataset class and transforms
    model.py                   BrainTumorCNN
    train.py                   Training and checkpointing
    evaluate.py                Test metrics
    predict.py                 Single-image inference
    find_errors.py             Error logging
  test_scripts/                Dataset and model sanity checks
  requirements.txt


9. TROUBLESHOOTING
------------------
Python not found      Add Python to PATH and activate the venv.
CUDA unavailable      Check the NVIDIA driver and install a CUDA build of
                      PyTorch, or run on CPU.
Dataset not found     Check the folder layout in section 1.
Out of memory         Reduce batch_size in train.py or evaluate.py.


10. LIMITATIONS
---------------
- Not clinically validated
- Works on single 2D images, not 3D volumes
- Low glioma recall
- No external-dataset evaluation; images with text overlays, collages or
  different contrast may give unreliable predictions
- Calibration has not been measured


11. FUTURE WORK
---------------
- Add a validation split and keep the test set for final evaluation
- Check for duplicate or same-patient images across splits
- Measure calibration (ECE, reliability diagram)
- Add Grad-CAM visualizations
- Compare against pretrained baselines
- Try intensity/contrast augmentation and experiment tracking


ACKNOWLEDGEMENTS
----------------
Dataset by Masoud Nickparvar (Kaggle). Built with PyTorch and the scientific
Python ecosystem.