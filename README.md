# Decentralization Voting using Blockchain

## How to Set Up and Run the Project (For Teammates)

We have intentionally excluded the `SOCOFing` dataset folder and the `node_modules` folder from the shared ZIP file. This brings the file size down from ~1.5 GB to just a few megabytes, making it easy to download and share.

### Prerequisites
Make sure you have the following installed on your machine:
- [Node.js](https://nodejs.org/en/download/) (for running the backend)
- [Python 3.x](https://www.python.org/downloads/) (for running the fingerprint authentication scripts)

### Step 1: Extract the Zip File
Unzip the `Voting_Project_Clean.zip` file into your desired directory.

### Step 2: Install Node Dependencies
Open your terminal (or Command Prompt), navigate to the `Voting system` folder, and install the necessary Node.js packages:
```bash
cd "Voting system"
npm install
```

### Step 3: Install Python Dependencies
The Python scripts require certain libraries to run (like OpenCV). You can install them by running:
```bash
pip install opencv-python numpy
```

### Step 4: Download the SOCOFing Dataset (Optional)
If you need to test the biometric authentication extensively:
1. Download the `SOCOFing` dataset from Kaggle.
2. Put the `SOCOFing` folder directly inside the `Voting system` directory (e.g. `Voting system/SOCOFing/Real/...`).
*Note: If you only want to test the logic, you can manually create a `SOCOFing/Real` and `SOCOFing/Altered` folder and place just 2 or 3 fingerprint images inside them.*

### Step 5: Run the Project
Start the backend server by running:
```bash
node server.js
```
Then, open the `voting-landing.html` file in the root directory in your web browser to start using the application.

---

## Documentation: Section 7 - IMPLEMENTATION AND CODES

Here is the proposed structure and content for **Section 7: Implementation and Codes** of your project documentation. It breaks down the technical stack and how the core modules are implemented.

### 7.1. Technology Stack Implementation
- **Frontend Layer**: Built using standard HTML, CSS, and Vanilla JavaScript. The interface handles routing, capturing fingerprint data via user uploads, and displaying election statistics (e.g., `admin-login.html`, `voting-landing.html`).
- **Server Layer**: A **Node.js** server running **Express.js** (`server.js`) acts as the central API gateway. It orchestrates communication between the frontend, the database, and the Python biometrics service.
- **Biometric Layer**: A dedicated microservice written in **Python** (`fingerprint_auth.py`). It exposes local HTTP endpoints via **Flask** so the Node.js server can pass biometric data. 
- **Database Layer**: **MongoDB** is used to store user data, encrypted votes, Election setups, and an initial "Election Commission (EC)" seed database.

### 7.2. Core Modules & Code Implementation

#### A. User Registration & Verification Module
- **Process**: Users submit details alongside a fingerprint. A Node.js API (`/api/register`) verifies the user doesn't already exist. The fingerprint is sent to the Python microservice for feature extraction and then saved directly to MongoDB. 
- **EC Batch Verification**: The Admin dashboard processes "pending" users by mapping their `voterId` and `dob` against the pre-seeded Election Commission Database (`ECVoter` model).

#### B. Biometric Authentication Module (OpenCV & ORB)
- **Image Preprocessing**: When a user logs in, the image is passed to `preprocess_fingerprint()` where it is resized, blurred (Gaussian), equalized (Histogram), and converted into binary emphasizes ridges (Adaptive Thresholding).
- **Feature Extraction**: The OpenCV ORB (Oriented FAST and Rotated BRIEF) algorithm detects keypoints and descriptors (`detectAndCompute`).
- **Feature Matching & RANSAC**: The Python logic uses `cv2.BFMatcher` to find the 2 nearest neighbors (k-NN) for each descriptor, applying Lowe's Ratio Test (0.7 threshold). If minimum matches are met, it uses the **RANSAC** algorithm (`cv2.findHomography`) to geometrically verify the mapping. The user is violently rejected if the structural alignment fails.

#### C. The Election & Vote Casting Module (Blockchain Simulation)
- **Immutable Storage**: While a literal P2P blockchain network is not deployed, the cryptographic principles of a blockchain are implemented. 
- **Vote Encryption**: The payload (`voterId|candidateName|electionId|timestamp`) is encrypted using **AES-256** inside the Node.js server to simulate a private blockchain transaction.
- **Transaction Hashing**: A `referenceId` is organically generated to serve as the transaction hash/receipt.
- **Storage**: The encrypted hash is stored permanently on the `Vote` database collection. This simulates putting a vote into a blockchain.

#### D. Consensus & Result Generation
- Results are heavily restricted until an election transitions to the `completed` state. An admin securely calls the `generate-results` API, aggregating the encrypted votes through a consensus service module ensuring transparency without compromising vote secrecy.
