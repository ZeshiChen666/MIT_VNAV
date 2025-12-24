#include "lk_feature_tracker.h"

#include <numeric>
#include <vector>

#include <glog/logging.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <ros/ros.h>

using namespace cv;
using namespace cv::xfeatures2d;

/**
   LK feature tracker Constructor.
*/
LKFeatureTracker::LKFeatureTracker() {
  // Feel free to modify if you want!
  cv::namedWindow(window_name_, cv::WINDOW_NORMAL);
}

LKFeatureTracker::~LKFeatureTracker() {
  // Feel free to modify if you want!
  cv::destroyWindow(window_name_);
}

/** TODO This is the main tracking function, given two images, it detects,
 * describes and matches features.
 * We will be modifying this function incrementally to plot different figures
 * and compute different statistics.
 @param[in] frame Current image frame
*/
void LKFeatureTracker::trackFeatures(const cv::Mat& frame) {

  // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  //  DELIVERABLE 7 | Feature Tracking: Lucas-Kanade Tracker
  // ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~  ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
  //
  // For this part, you will need to:
  //
  //   1. Using OpenCV’s documentation and the C++ API for the LK tracker, track
  //   features for the video sequences we provided you by using the Harris
  //   corner detector (like here). Show the feature tracks at a given frame
  //   extracted when using the Harris corners (consider using the 'show'
  //   function below)
  //
  //   Hint 1: take a look at cv::goodFeaturesToTrack and cv::calcOpticalFlowPyrLK
  //
  //   2. Add an extra entry in the table you made previously for the Harris +
  //   LK tracker
  //
  //   Note: LKFeatureTracker does not inherit from the base tracker like other
  //   feature trackers, so you need to also implement the statistics gathering
  //   code right here.
  //
  // ~~~~ begin solution
  //
  //     **** FILL IN HERE ***
  // 确保输入帧是灰度图
  cv::Mat gray;
  cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

  // 初始化或清除跟踪点
  static std::vector<cv::Point2f> prev_points;
  static cv::Mat prev_gray;

  if (prev_points.empty()) {
    // 使用 Harris 角点检测器检测初始特征点
    std::vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(
        gray, corners, /*maxCorners=*/100, /*qualityLevel=*/0.01, /*minDistance=*/10,
        cv::Mat(), /*blockSize=*/3, /*useHarrisDetector=*/true, /*k=*/0.04);

    // 保存检测到的特征点和灰度图
    prev_points = std::move(corners);
    prev_gray = gray.clone();
    return; // 第一次调用时没有足够的数据进行跟踪
  }

  // 使用 Lucas-Kanade 光流法跟踪特征点
  std::vector<cv::Point2f> curr_points;
  std::vector<uchar> status;
  std::vector<float> err;
  cv::calcOpticalFlowPyrLK(prev_gray, gray, prev_points, curr_points, status, err);

  // 计算有效特征点的数量
  int valid_count = std::accumulate(status.begin(), status.end(), 0);

  // 显示特征轨迹
  show(frame, prev_points, curr_points);

  // 更新前一帧的特征点和灰度图
  prev_points.clear();
  //代之以，只替换那些成功被跟踪的点
  /*std::vector<cv::Point2f>new_prev_points;
  for(size_t i=0;i<status.size();++i){
  	if(status[i]){
  		new_prev_points.push_back(curr_points[i]);
  	}
  }
  prev_points =std::move(new_prev_points);*/
  
  for (size_t i = 0; i < status.size(); ++i) {
    if (status[i]) {
      prev_points.push_back(curr_points[i]);
    }
  }
  prev_gray = gray.clone();

  // 输出统计信息
  LOG(INFO) << "Tracked " << valid_count << " valid features.";
  //
  // ~~~~ end solution
  // ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
  //                             end deliverable 7
  // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

}

/** TODO Display image with tracked features from prev to curr on the image
 * corresponding to 'frame'
 * @param[in] frame The current image frame, to draw the feature track on
 * @param[in] prev The previous set of keypoints
 * @param[in] curr The set of keypoints for the current frame
 */
void LKFeatureTracker::show(const cv::Mat& frame, std::vector<cv::Point2f>& prev,
                            std::vector<cv::Point2f>& curr) {
  // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  // ~~~~ begin solution
  //
  //     **** FILL IN HERE ***
  //
  //     Hint: look at cv::line and cv::cirle functions.
  //     Hint 2: use imshow to display the image
  //
   // 复制当前帧以便绘制
  cv::Mat display_frame = frame.clone();

  // 遍历所有的点，并绘制轨迹
  for (size_t i = 0; i < prev.size(); ++i) {
    cv::line(display_frame, prev[i], curr[i], cv::Scalar(0, 255, 0), 2); // 绿色线
    cv::circle(display_frame, curr[i], 3, cv::Scalar(0, 0, 255), -1);    // 红色圆
  }

  // 显示绘制结果
  cv::imshow(window_name_, display_frame);
  cv::waitKey(1); // 等待一段时间以显示图像
  // ~~~~ end solution
  // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
}

/** Compute Inlier Mask out of the given matched keypoints.
 @param[in] pts1 List of keypoints detected on the first image.
 @param[in] pts2 List of keypoints detected on the second image.
 @param[out] inlier_mask Mask indicating inliers (1) from outliers (0).
*/
void LKFeatureTracker::inlierMaskComputation(const std::vector<cv::Point2f>& pts1,
                                             const std::vector<cv::Point2f>& pts2,
                                             std::vector<uchar>* inlier_mask) const {
  CHECK_NOTNULL(inlier_mask);

  static constexpr double max_dist_from_epi_line_in_px = 3.0;
  static constexpr double confidence_prob = 0.99;
  try {
    findFundamentalMat(pts1, pts2, CV_FM_RANSAC,
                       max_dist_from_epi_line_in_px, confidence_prob,
                       *inlier_mask);
  } catch(...) {
    ROS_WARN("Inlier Mask could not be computed, this can happen if there"
             "are not enough features tracked.");
  }
}
