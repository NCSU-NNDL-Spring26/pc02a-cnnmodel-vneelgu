# PC2a - CNN Model for Acoustic Classification

The notebooks in this repo will walk you through the extraction of Mel Spectrograms from audio data (`ExtractMel.ipynb`), and the training and evaluation of a basic CNN model (`MLPModel.ipynb`). Make sure you go over each notebook in the order specified. You may need to make some minor modifications to the them (e.g., changing directory paths or changing the names of the functions called).

The scripts are set up to run in the JupyterHub. Given that we have some restrictions in memory for the hub, please delete the raw data files from `/home/jovyan/Data/Train/` and upload the new files in `/home/jovyan/Data/Post_Mel/`. These files are the output of `ExtractMel.ipynb` and they can be found in the Google Drive folder linked in Moodle.

Your main task is to: Modify the `CNN_Advanced` class in the `models.py` file so that the `features` block of the new model has two convolutional layers (instead of the one provided in the Baseline) and each layer should be followed by a MaxPooling of size 8. Make sure that the output layer for each convolutional layer is 4. For the `classfier` block, make sure to add an intermediate linear layer followed with a nonlinear activation. Make sure that this new layer has 16 neurons. Use ReLU activation functions, and build on the `Sequential` architectures from the `CNN_Baseline` class.

Complete this task after you completed the exploratory data analysis and the MFCC extraction portions. Note that you are welcome to modify the notebooks as needed to help you debug your code, but you should only modify the python scripts between the delineated sections starting with
```
### <--- START OF YOUR CODE
```
and ending with
```
### END OF YOUR CODE --->
```
