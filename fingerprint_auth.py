"""
Fingerprint Authentication System using Machine Learning
This module handles fingerprint enrollment and verification using computer vision and ML
FIXED VERSION - Proper security thresholds to prevent false positives
"""

import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import hashlib
import json
import os
from datetime import datetime
import pickle
import pymongo

class FingerprintAuthenticator:
    """
    Fingerprint authentication system using ORB feature matching and RANSAC
    """
    
    def __init__(self, mongo_uri='mongodb://localhost:27017/', db_name='voting-system', collection_name='fingerprints'):
        """
        Initialize the fingerprint authenticator
        
        Args:
            mongo_uri: MongoDB connection string
            db_name: Database name
            collection_name: Collection name for fingerprints
        """
        # MongoDB Connection
        try:
            self.client = pymongo.MongoClient(mongo_uri)
            self.db = self.client[db_name]
            self.collection = self.db[collection_name]
            # Create index on voter_id
            self.collection.create_index("voter_id", unique=True)
            print(f"Connected to MongoDB: {db_name}.{collection_name}")
        except Exception as e:
            print(f"MongoDB Connection Error: {e}")
            raise e

        # ORB keypoint detector
        self.orb = cv2.ORB_create(nfeatures=1000)
        # Brute-Force Matcher with Hamming distance (for binary descriptors like ORB)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        
        # FIXED: Security Thresholds - Much more stringent
        self.ratio_threshold = 0.7       # Stricter Lowe's ratio test (was 0.75)
        self.min_match_count = 50        # CRITICAL FIX: Increased from 10 to 50
        self.min_match_percentage = 60   # NEW: At least 60% of matches must be inliers
        self.min_enrollment_features = 100  # NEW: Minimum features required for enrollment
        
        # Optional: Migrate legacy JSON data if it exists
        self._migrate_legacy_data('fingerprint_db.json')
        
    def _migrate_legacy_data(self, json_path):
        """Migrate existing JSON data to MongoDB if present"""
        if os.path.exists(json_path):
            try:
                print(f"Found legacy data file: {json_path}. Migrating to MongoDB...")
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    
                count = 0
                for voter_id, record in data.items():
                    # Check if already exists in DB
                    if not self.collection.find_one({"voter_id": voter_id}):
                        self.collection.insert_one(record)
                        count += 1
                
                print(f"Migration complete. {count} records imported.")
                
                # Optional: Rename file to avoid re-migration attempts (or just keep check)
                os.rename(json_path, json_path + '.migrated')
                
            except Exception as e:
                print(f"Migration Error: {e}")

    def preprocess_fingerprint(self, image_path):
        """
        Preprocess fingerprint image
        """
        # Read image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            raise ValueError("Could not read image")
        
        # Resize to standard size
        img = cv2.resize(img, (300, 300))
        
        # Apply Gaussian blur
        img = cv2.GaussianBlur(img, (5, 5), 0)
        
        # Apply histogram equalization
        img = cv2.equalizeHist(img)
        
        # Apply adaptive thresholding
        img = cv2.adaptiveThreshold(
            img, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        return img
    
    def extract_features(self, preprocessed_image):
        """
        Extract ORB features
        """
        keypoints, descriptors = self.orb.detectAndCompute(preprocessed_image, None)
        return keypoints, descriptors
    
    def is_user_enrolled(self, voter_id):
        """Check if user exists in DB"""
        return self.collection.find_one({"voter_id": voter_id}) is not None

    def enroll_user(self, voter_id, fingerprint_image_path, user_data):
        """
        Enroll a new user
        """
        try:
            if self.is_user_enrolled(voter_id):
                return False, "User already enrolled"
            
            preprocessed = self.preprocess_fingerprint(fingerprint_image_path)
            keypoints, descriptors = self.extract_features(preprocessed)
            
            # FIXED: Increased minimum feature requirement from 20 to 100
            if descriptors is None or len(keypoints) < self.min_enrollment_features:
                return False, f"Fingerprint quality too low (need at least {self.min_enrollment_features} features, found {len(keypoints) if keypoints else 0})"

            # NEW: Log enrollment quality
            print(f"ENROLLMENT: Voter {voter_id} - Features detected: {len(keypoints)}")

            user_record = {
                'voter_id': voter_id,
                'fingerprint_descriptors': descriptors.tolist(), # Convert numpy array to list for MongoDB
                'fingerprint_keypoints': [kp.pt for kp in keypoints],
                'feature_count': len(keypoints),  # NEW: Store for debugging
                'user_data': user_data,
                'enrollment_date': datetime.now().isoformat(),
            }
            
            self.collection.insert_one(user_record)
            
            return True, f"User enrolled successfully with {len(keypoints)} features"
            
        except Exception as e:
            return False, f"Enrollment failed: {str(e)}"
    
    def authenticate_user(self, voter_id, fingerprint_image_path):
        """
        Authenticate user using k-NN + Lowe's Ratio + RANSAC Geometric Verification
        FIXED: Proper thresholds to prevent false positives
        """
        try:
            user_record = self.collection.find_one({"voter_id": voter_id})
            
            if not user_record:
                return False, 0.0, "Voter ID not found"
            
            if 'fingerprint_descriptors' not in user_record:
                return False, 0.0, "Legacy data. Re-enroll required."
            
            if 'fingerprint_keypoints' not in user_record:
                return False, 0.0, "Old format (no keypoints). Re-enroll required."
                
            enrolled_descriptors = np.array(
                user_record['fingerprint_descriptors'], dtype=np.uint8
            )
            enrolled_keypoints_pts = user_record['fingerprint_keypoints']
            
            preprocessed = self.preprocess_fingerprint(fingerprint_image_path)
            keypoints, current_descriptors = self.extract_features(preprocessed)
            
            if current_descriptors is None:
                 return False, 0.0, "Could not extract features from input"

            # NEW: Better logging
            print(f"\\n{'='*60}")
            print(f"AUTHENTICATION ATTEMPT: Voter {voter_id}")
            print(f"{'='*60}")
            print(f"Enrolled features: {len(enrolled_descriptors)}")
            print(f"Current features:  {len(current_descriptors)}")

            if len(enrolled_descriptors) < 2 or len(current_descriptors) < 2:
                return False, 0.0, "Insufficient features for matching"

            # 1. k-NN Matching
            matches = self.matcher.knnMatch(enrolled_descriptors, current_descriptors, k=2)
            
            # 2. Lowe's Ratio Test (FIXED: Now 0.7 instead of 0.75)
            good_matches = []
            for match_set in matches:
                if len(match_set) == 2:
                    m, n = match_set
                    if m.distance < self.ratio_threshold * n.distance:
                        good_matches.append(m)
            
            print(f"Good matches (Ratio Test): {len(good_matches)}")

            if len(good_matches) < self.min_match_count:
                print(f"REJECTED: Insufficient matches ({len(good_matches)} < {self.min_match_count})")
                print(f"{'='*60}\\n")
                return False, 0.0, f"Insufficient matches ({len(good_matches)} good matches, need {self.min_match_count})"

            # 3. RANSAC Geometric Verification
            # Extract location of good matches
            src_pts = np.float32([ enrolled_keypoints_pts[m.queryIdx] for m in good_matches ]).reshape(-1,1,2)
            dst_pts = np.float32([ keypoints[m.trainIdx].pt for m in good_matches ]).reshape(-1,1,2)
            
            # Find Homography
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            if mask is None:
                print(f"REJECTED: Geometric verification failed (No homography)")
                print(f"{'='*60}\\n")
                return False, 0.0, "Geometric verification failed (No homography)"
                
            matchesMask = mask.ravel().tolist()
            inliers_count = sum(matchesMask)
            
            # FIXED: Calculate match percentage
            match_percentage = (inliers_count / len(good_matches)) * 100 if good_matches else 0
            
            # FIXED: Score based on 100 inliers instead of 40
            score = min(1.0, inliers_count / 100.0)
            
            print(f"RANSAC Inliers: {inliers_count}/{len(good_matches)} ({match_percentage:.1f}%)")
            print(f"Confidence Score: {score:.3f}")

            # FIXED: Two-part validation
            # 1. Absolute minimum inliers
            # 2. Percentage of good matches that are inliers
            if inliers_count >= self.min_match_count and match_percentage >= self.min_match_percentage:
                print(f" AUTHENTICATED: Passed all checks")
                print(f"{'='*60}\\n")
                return True, float(score), f"Authentication successful (Inliers: {inliers_count}, Match%: {match_percentage:.1f}%)"
            else:
                reason = []
                if inliers_count < self.min_match_count:
                    reason.append(f"Low inlier count ({inliers_count} < {self.min_match_count})")
                if match_percentage < self.min_match_percentage:
                    reason.append(f"Low match percentage ({match_percentage:.1f}% < {self.min_match_percentage}%)")
                
                print(f" REJECTED: {', '.join(reason)}")
                print(f"{'='*60}\\n")
                return False, float(score), f"Authentication failed: {', '.join(reason)}"
                
        except Exception as e:
            print(f"DEBUG: Auth Error: {e}")
            import traceback
            traceback.print_exc()
            return False, 0.0, f"Authentication failed: {str(e)}"
    
    def get_user_data(self, voter_id):
        user_record = self.collection.find_one({"voter_id": voter_id})
        if user_record:
            return user_record.get('user_data')
        return None
    
    def update_security_threshold(self, new_min_inliers=None, new_match_percentage=None):
        """
        Update security thresholds
        
        Args:
            new_min_inliers: Minimum number of RANSAC inliers (default: 50)
            new_match_percentage: Minimum percentage of matches that must be inliers (default: 60)
        """
        if new_min_inliers is not None:
            self.min_match_count = int(new_min_inliers)
            print(f"Updated min_match_count to {self.min_match_count}")
        
        if new_match_percentage is not None:
            self.min_match_percentage = float(new_match_percentage)
            print(f"Updated min_match_percentage to {self.min_match_percentage}%")
        
        return True
    
    def get_enrollment_stats(self):
        """Get statistics about enrolled users"""
        return {
            'total_users': self.collection.count_documents({}),
            'database_path': 'MongoDB',
            'min_match_count': self.min_match_count,
            'min_match_percentage': self.min_match_percentage,
            'ratio_threshold': self.ratio_threshold
        }

    def scan_fingerprint_device(self):
        """
        Simulate/Connect to physical fingerprint scanner
        
        FIXED: Now returns a note that this is simulated
        In production, replace this with actual scanner SDK
        
        Returns:
            base64_image: Base64 encoded fingerprint image or None if failed
            message: Status message
        """
        import time
        import base64
        
        try:
            # --- MOCK IMPLEMENTATION ---
            # WARNING: This generates random noise for testing
            # In PRODUCTION, replace with actual fingerprint scanner SDK
            
            print(" WARNING: Using MOCK scanner (random noise)")
            print("   For real testing, upload actual fingerprint images")
            print("   Or integrate with hardware scanner SDK")
            time.sleep(1)
            
            # Generate RANDOM noise image 
            random_image = np.random.randint(0, 255, (300, 300), dtype=np.uint8)
            
            # Add some structure
            cv2.circle(random_image, (150, 150), 100, (0), 2)
            cv2.putText(random_image, f"MOCK SCAN", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0), 2)
            cv2.putText(random_image, f"{int(time.time())}", (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0), 2)
            
            # Encode to PNG then Base64
            _, buffer = cv2.imencode('.png', random_image)
            mock_image_b64 = base64.b64encode(buffer).decode('utf-8')
            
            return f"data:image/png;base64,{mock_image_b64}", " MOCK scan (use real images for testing)"
            
        except Exception as e:
            return None, f"Scanner error: {str(e)}"


# Example usage and Flask API integration
if __name__ == "__main__":
    from flask import Flask, request, jsonify
    from flask_cors import CORS
    import base64
    
    app = Flask(__name__)
    CORS(app)
    
    # Initialize authenticator
    auth_system = FingerprintAuthenticator()
    
    print("\\n" + "="*70)
    print("FINGERPRINT AUTHENTICATION SYSTEM - FIXED VERSION (MONGODB ENABLED)")
    print("="*70)
    print(f"Security Settings:")
    print(f"  - Minimum RANSAC inliers: {auth_system.min_match_count}")
    print(f"  - Minimum match percentage: {auth_system.min_match_percentage}%")
    print(f"  - Ratio threshold: {auth_system.ratio_threshold}")
    print(f"  - Minimum enrollment features: {auth_system.min_enrollment_features}")
    print("="*70 + "\\n")
    
    @app.route('/api/check-voter-id', methods=['POST'])
    def check_voter_id():
        """Check if voter ID is already registered"""
        try:
            data = request.json
            voter_id = data.get('voter_id')
            
            exists = auth_system.is_user_enrolled(voter_id)
            
            return jsonify({
                'exists': exists,
                'voter_id': voter_id
            })
            
        except Exception as e:
            return jsonify({
                'exists': False,
                'message': str(e)
            }), 400
    
    @app.route('/api/enroll', methods=['POST'])
    def enroll():
        """Enroll new user endpoint"""
        try:
            data = request.json
            voter_id = data.get('voter_id')
            fingerprint_base64 = data.get('fingerprint')
            user_data = data.get('user_data')
            
            # Decode base64 image
            image_data = base64.b64decode(fingerprint_base64.split(',')[1])
            image_path = f'temp_{voter_id}.png'
            
            with open(image_path, 'wb') as f:
                f.write(image_data)
            
            # Enroll user
            success, message = auth_system.enroll_user(voter_id, image_path, user_data)
            
            # Clean up temp file
            if os.path.exists(image_path):
                os.remove(image_path)
            
            return jsonify({
                'success': success,
                'message': message
            })
            
        except Exception as e:
            return jsonify({
                'success': False,
                'message': str(e)
            }), 400
    
    @app.route('/api/authenticate', methods=['POST'])
    def authenticate():
        """Authenticate user endpoint"""
        try:
            data = request.json
            voter_id = data.get('voter_id')
            fingerprint_base64 = data.get('fingerprint')
            dob = data.get('dob')
            
            # First check if user exists
            if not auth_system.is_user_enrolled(voter_id):
                return jsonify({
                    'success': False,
                    'confidence': 0.0,
                    'message': 'Voter ID not found'
                }), 404
            
            # Verify date of birth
            user_data = auth_system.get_user_data(voter_id)
            if user_data and dob:
                if user_data.get('dob') != dob:
                    return jsonify({
                        'success': False,
                        'confidence': 0.0,
                        'message': 'Date of Birth does not match'
                    }), 401
            
            # Decode base64 image
            image_data = base64.b64decode(fingerprint_base64.split(',')[1])
            image_path = f'temp_{voter_id}_auth.png'
            
            with open(image_path, 'wb') as f:
                f.write(image_data)
            
            # Authenticate
            success, confidence, message = auth_system.authenticate_user(
                voter_id, image_path
            )
            
            # Get user data if authenticated
            user_data_response = None
            if success:
                user_data_response = auth_system.get_user_data(voter_id)
            
            # Clean up temp file
            if os.path.exists(image_path):
                os.remove(image_path)
            
            return jsonify({
                'success': success,
                'confidence': float(confidence),
                'message': message,
                'user_data': user_data_response
            })
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({
                'success': False,
                'message': str(e)
            }), 400
    
    @app.route('/api/stats', methods=['GET'])
    def stats():
        """Get system statistics"""
        return jsonify(auth_system.get_enrollment_stats())

    @app.route('/api/scan-fingerprint', methods=['POST'])
    def scan_fingerprint():
        """
        Trigger physical fingerprint scanner
        """
        fingerprint_data, message = auth_system.scan_fingerprint_device()
        
        if fingerprint_data:
            return jsonify({
                'success': True,
                'fingerprint': fingerprint_data,
                'message': message
            })
        else:
            return jsonify({
                'success': False,
                'message': message
            }), 500
    
    @app.route('/api/update-threshold', methods=['POST'])
    def update_threshold():
        """
        Update security thresholds (for testing/tuning)
        """
        try:
            data = request.json
            min_inliers = data.get('min_inliers')
            match_percentage = data.get('match_percentage')
            
            auth_system.update_security_threshold(min_inliers, match_percentage)
            
            return jsonify({
                'success': True,
                'current_settings': {
                    'min_match_count': auth_system.min_match_count,
                    'min_match_percentage': auth_system.min_match_percentage
                }
            })
        except Exception as e:
            return jsonify({
                'success': False,
                'message': str(e)
            }), 400
    
    print("Starting Fingerprint Authentication Server...")
    print("Server running on http://localhost:5000")
    print("IMPORTANT: For real testing, use actual fingerprint images.")
    print("The mock scanner returns random noise.")
    app.run(debug=True, port=5000)
