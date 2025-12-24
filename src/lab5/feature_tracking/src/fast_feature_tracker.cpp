// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
//  16.485 - Fall 2019  - Lab 5 coding assignment
// ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~  ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
//
//  In this code, we ask you to implement an ORB feature tracker derived class
//  that inherits from your FeatureTracker base class.
//
// NOTE: Deliverables for the TEAM portion of this assignment start at number 3
// and end at number 7. If you have completed the parts labeled Deliverable 3-7,
// you are done with the TEAM portion of the lab. Deliverables 1-2 are
// individual.
//
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
//  DELIVERABLE 6 (continued) | Comparing Feature Matching on Real Data
// ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~  ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
//
// For this part, you will need to implement the same functions you've just
// implemented in the case of SIFT, SURF, and ORB, but now for FAST+BRIEF.
//
// NOTE: We do not provide much template code for this section or the corresponding
// header file (fast_feature_tracker.h), but you should define and implement
// the same set of functions as for SIFT and SURF (see the template code for
// those cases for reference as needed)
//
// NOTE: Don't forget to modify the CMakeLists.txt to add these files!
//
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
//
#include "fast_feature_tracker.h"
#include <opencv2/features2d.hpp>
#include <glog/logging.h>

using namespace cv;
using namespace cv::xfeatures2d;

FastFeatureTracker::FastFeatureTracker()
    : detector(FastFeatureDetector::create()),
    brief_descriptor(cv::xfeatures2d::BriefDescriptorExtractor::create()) {
}

void FastFeatureTracker::detectKeypoints(const cv::Mat& img,
    std::vector<cv::KeyPoint>* keypoints) const {
    CHECK_NOTNULL(keypoints);
    detector->detect(img, *keypoints);
}

void FastFeatureTracker::describeKeypoints(const cv::Mat& img,
    std::vector<cv::KeyPoint>* keypoints,
    cv::Mat* descriptors) const {
    CHECK_NOTNULL(keypoints);
    CHECK_NOTNULL(descriptors);

    // Use BRIEF to compute descriptors for the FAST keypoints
    brief_descriptor->compute(img, *keypoints, *descriptors);
}

void FastFeatureTracker::matchDescriptors(const cv::Mat& descriptors_1,
    const cv::Mat& descriptors_2,
    std::vector<std::vector<cv::DMatch>>* matches,
    std::vector<cv::DMatch>* good_matches) const {
    CHECK_NOTNULL(matches);

    // Since BRIEF produces binary descriptors, BFMatcher with Hamming distance is used
    cv::BFMatcher matcher(cv::NORM_HAMMING);

    // Match descriptors using kNN with k=2
    matcher.knnMatch(descriptors_1, descriptors_2, *matches, 2);

    // Apply ratio test to filter good matches
    good_matches->clear();
    for (const auto& match_pair : *matches) {
        if (match_pair.size() < 2) continue;

        // Use ratio test with threshold appropriate for binary descriptors
        if (match_pair[0].distance < 0.8 * match_pair[1].distance) {
            good_matches->push_back(match_pair[0]);
        }
    }
}
