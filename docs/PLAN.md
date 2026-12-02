### **Snapshot WI** \- Oh Deer 🦌

ML Marathon 2026 \
September 9 \- December 9 

---

Index

* [Quick Links](#quick-links-🔗)  
* [Logistics](#logistics-🗺️)  
  * [Communication](#communication)  
  * [Team Meetings](#team-meetings)  
* [Challenge](#challenge⚡)  
  * [Overview](#overview)  
  * [Evaluation](#evaluation)  
  * [Data](#data)  
  * [Observations](#observations)  
  * [Pre-modeling ideas](#ideas)  
* [AI Use Agreement](#ai-use-agreement)  
* [Misc](#heading=h.s5nbvxqqmbw1)

### ---

### **Quick Links 🔗** {#quick-links-🔗}

[Marathon Schedule](https://ml-marathon.wisc.edu/schedule/)  
[Kaggle Challenge Description](https://www.kaggle.com/competitions/snapshot-wi-oh-deer)  
[GitHub Repo](https://github.com/kishanKOTA/ML-Marathon-2026)  

---

### **Challenge⚡** {#challenge⚡}

#### Overview {#overview}

Use Snapshot Wisconsin trail camera images of deer to create a model that detects **age** and **antlers**.

Age

* **Young deer** have bright spots in their fur  
* **Adult deers** have no spots, unless caused by discoloration which is visually distinct

Antlers

* **Antlered deer** when larger than or equal to 3 inches (longer than ear)  
* **Antlerless deer** when smaller than 3 inches

Additionally, we can try to extract additional information such as time of year/day, the animal’s state (alert or relaxed),  land cover characteristics, etc. These additional predictions won’t have ground truth.

#### Evaluation {#evaluation}

UPDATE (2026-12-01): updated to match the current Kaggle Evaluation page, which differs from the rubric we first recorded here (speed was listed as 15 points and ease of use as 10; the metric wasn't specified). The page is the canonical version.

We will be evaluated on (150 points total):

* Accuracy: **macro F1 over the three valid combined classes** (ADULT\_ANTLERED, ADULT\_ANTLERLESS, YOUNG\_ANTLERLESS), x 100 \- \[100 points\]. Age and antler status are joined into one label per image and matched to the ground truth by `filename`; a YOUNG\_ANTLERED prediction is always wrong. Implemented in `metrics/competition.py`.  
* Additional predictions beyond age and antlers, useful for ecological research or management, predicted for every image \- \[15 points\]  
* Ease of use: setup and use outside the submission, including maintainability by research software engineers (self-report successes and potential failures) \- \[15 points\]  
* Speed: self-reported seconds to predict the entire final dataset, including all cleaning and processing \- \[10 points\]  
* Efficiency: self-reported compute resources used for inference (CPU, memory, GPU) \- \[10 points\]  
* Required elements met (Yes/No; missing ones may be penalized or disqualified)

Submission file: one row per image with `filename`, `antler_status` (ANTLERED/ANTLERLESS), `age_status` (ADULT/YOUNG). The evaluation images come with a CSV of bounding boxes and months.

We submit one Writeup as a team. We can edit and resubmit it as many times as we want before the deadline. The submission **deadline is December 2**

#### Data {#data}

4880 images of deer, a ground truth data file containing bounding boxes (Snapshot\_WI-Oh\_Deer\_data-v2.csv), and locations at the county level (Snapshot\_WI-Oh\_Deer\_locs-v2.csv).

#### Observations {#observations}

* Images during the day are colored, at night black and white  
* Motion blur seems to be common  
* Varying levels of lighting in day images


#### Pre-modeling ideas {#ideas}

1. Read Challenge Description - Understand the requirements and goals on the challenge on the Kaggle page. Summarize objectives and priorities in a shared team doc
2. Research prior work - Look at papers, articles, tutorials to identify common methods/models applied to this task 
3. Exploratory Data Analysis (EDA) - Look at the challenge’s images and get a sense of image and label format/dimensions
4. Set up repository and contribution guidelines - Including branch naming, 	PR size, commit messages, etc
5. Choose performance metrics and baselines - Determine what metrics to evaluate model performance and look at other camera trap benchmarks for comparison
6. Choose train-test-validate split - And organize images in the repo accordingly (maybe set up an automated way to fetch from Kaggle directly)

---

### **AI Use Agreement** {#ai-use-agreement}

We talked about how AI could generate code that would write the entire project for us, and how we want to use this marathon as an opportunity to learn. We also know that AI itself is a great tool, and there is value in using it to help us with the challenge. So these are some guidelines we will try to follow and adjust as we go:

Fine to use for ✅

* Planning, learning, and explanations of code or syntax  
* Troubleshooting code

Not fine for ❌

* Generating our entire training pipeline  
* Commit and merge PRs on our behalf

UPDATE: After September 23 sprint, we decided to move away from off-the-shelf models like YOLO and MegaDetector and instead build simple CNNs in PyTorch by hand, with no AI-generated model code, that classifies trail-cam images for age and antler status. From there, each member picks one part of the model to tinker with (e.g. image preprocessing, augmentation, architecture) to maximize learning, and we compare results in `logs/experiments.md`. AI remains fine for shared plumbing (data download, cropping, train/val split), explanations, and troubleshooting.
