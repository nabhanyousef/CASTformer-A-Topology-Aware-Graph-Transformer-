# Sample dataset (synthetic, for testing the code only)

These 64 images (4 classes x 16) are **computer-generated placeholders**. They are NOT photographs
of castings and are NOT the proprietary dataset used in the CASTformer++ paper. They exist so the
code can be run end to end and the folder layout is clear. Accuracy on them says nothing about
real defect detection.

Layout expected by `train.py`:

    images/
      crack/       *.jpg
      misrun/      *.jpg
      porosity/    *.jpg
      shrinkage/   *.jpg

Run:

    python train.py --data sample_dataset/images --model castformerpp --epochs 2 \
        --batch_size 8 --workers 2 --vit vit_tiny_patch16_224 --no_pretrained

To use real data, replace the images with your own photographs, keeping one sub-folder per class.
Real data (the paper's 51,000 images) is available from the authors on reasonable request.
