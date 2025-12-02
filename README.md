# Landmark Classification and Tagging for Social Media

In this project, I used several LLMs to classify social media images and identify landmarks.

I built a data-processing pipeline to process real-world user-supplied images to predict where those photos were taken by recognizing landmarks in the background. 

### Problem Statement

Photo-sharing and photo-storage services like to have location data for each photo that is uploaded. With the location data, these services can build advanced features, such as automatic suggestion of relevant tags or automatic photo organisation, which help provide a compelling user experience. Although a photo's location can often be determined by examining its metadata, many photos uploaded to these services lack location metadata. This can happen when, for example, the camera capturing the picture does not have GPS, or if a photo's metadata is scrubbed due to privacy concerns.

If no location metadata for an image is available, one way to infer the location is to detect and classify a discernible landmark in the image. Given the large number of landmarks across the world and the immense volume of images that are uploaded to photo-sharing services, using human judgment to classify these landmarks would not be feasible.

In this project, I addressed this problem by building a CNN-powered app to automatically predict the location of the image based on any landmarks depicted in the image. At the end of this project, the app was able to accept any user-supplied image as input and suggest the top k most relevant landmarks from 50 possible landmarks across the world.

#### Setting up locally

This setup requires a bit of familiarity with creating a working deep learning environment.

1. Open a terminal and clone the repository, then navigate to the downloaded folder:
	
	```	
		git clone https://github.com/udacity/cd1821-CNN-project-starter.git
		cd cd1821-CNN-project-starter
	```
    
2. Create a new conda environment with python 3.7.6:

    ```
        conda create --name udacity_cnn_project -y python=3.7.6
        conda activate udacity_cnn_project
    ```
    
    NOTE: you will have to execute `conda activate udacity_cnn_project` for every new terminal session.
    
3. Install the requirements of the project:

    ```
        pip install -r requirements.txt
    ```

4. Install and open Jupyter lab:
	
	```
        pip install jupyterlab
		jupyter lab
	```

 ## Dataset Info

The landmark images are a subset of the Google Landmarks Dataset v2.


inspired by Udacity :)


