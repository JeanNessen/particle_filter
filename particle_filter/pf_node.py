import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose, PoseArray, Quaternion
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np
import math
import os
import csv
from particle_filter.particle_filter import ParticleFilter

class PFNode(Node):
    def __init__(self):
        super().__init__('pf_node')
        
        # Parameters
        self.declare_parameter('num_particles', 100)
        self.declare_parameter('x_min', -15.0)
        self.declare_parameter('x_max', 15.0)
        self.declare_parameter('y_min', -15.0)
        self.declare_parameter('y_max', 15.0)
        self.declare_parameter('process_noise_v', 0.1) # m/s
        self.declare_parameter('process_noise_w', 0.1) # rad/s
        self.declare_parameter('measurement_noise', 0.5) # m
        self.declare_parameter('landmarks_file', '') # Path to CSV
        
        num_particles = self.get_parameter('num_particles').value
        x_min = self.get_parameter('x_min').value
        x_max = self.get_parameter('x_max').value
        y_min = self.get_parameter('y_min').value
        y_max = self.get_parameter('y_max').value
        
        self.process_noise_v = self.get_parameter('process_noise_v').value
        self.process_noise_w = self.get_parameter('process_noise_w').value
        self.measurement_noise = self.get_parameter('measurement_noise').value
        landmarks_file = self.get_parameter('landmarks_file').value
        
        # Initialize Particle Filter
        self.pf = ParticleFilter(num_particles, x_min, x_max, y_min, y_max)
        
        # Load Landmarks
        self.landmarks = {}
        if landmarks_file and os.path.exists(landmarks_file):
            self.load_landmarks(landmarks_file)
        else:
            self.get_logger().warn("Landmarks file not provided or not found. Waiting for parameter...")
        
        # State
        self.last_odom_time = None
        
        # Publishers
        self.est_pub = self.create_publisher(Odometry, '/robot_estimated_odometry', 10)
        self.cloud_pub = self.create_publisher(PoseArray, '/particle_cloud', 10)
        
        # Subscribers
        self.odom_sub = self.create_subscription(Odometry, '/robot_noisy', self.odom_callback, 10)
        self.obs_sub = self.create_subscription(PointCloud2, '/landmarks_observed', self.obs_callback, 10)
        
        self.get_logger().info("Particle Filter Node Initialized")

    def load_landmarks(self, filepath):
        try:
            with open(filepath, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row or row[0].startswith('#'):
                        continue
                    try:
                        lm_id = int(row[0])
                        x = float(row[1])
                        y = float(row[2])
                        self.landmarks[lm_id] = (x, y)
                    except ValueError:
                        continue
            self.get_logger().info(f"Loaded {len(self.landmarks)} landmarks from {filepath}")
        except Exception as e:
            self.get_logger().error(f"Failed to load landmarks: {e}")

    def odom_callback(self, msg):
        current_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        
        if self.last_odom_time is None:
            self.last_odom_time = current_time
            # Optional: Initialize particles around first odometry if desired, 
            # but task says "Uniformly distribute", so we stick to that.
            # Or we could re-initialize if distribution is too uniform?
            # Sticking to uniform as per Task A1.
            return
            
        dt = current_time - self.last_odom_time
        self.last_odom_time = current_time
        
        # Extract control inputs from Odometry twist
        # Note: fake_robot publishes global velocity in twist.linear.x and .y
        # We need the magnitude for the scalar linear velocity v
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        v = math.sqrt(vx**2 + vy**2)
        
        w = msg.twist.twist.angular.z
        
        # Prediction Step
        self.pf.predict(dt, v, w, self.process_noise_v, self.process_noise_w)
        
        # Publish Estimate (Prediction only if no update yet)
        self.publish_estimate(msg.header.stamp)
        self.publish_cloud(msg.header.stamp)

    def obs_callback(self, msg):
        # Extract observations
        # PointCloud2: x, y, z, id
        # We need to parse this.
        
        observations = []
        try:
            # pc2.read_points returns a generator
            for point in pc2.read_points(msg, field_names=("id", "x", "y"), skip_nans=True):
                # The type might be float, cast to int for ID
                lm_id = int(point[0])
                x = float(point[1])
                y = float(point[2])
                observations.append((lm_id, x, y))
        except Exception as e:
            self.get_logger().error(f"Failed to read point cloud: {e}")
            return
            
        if not observations:
            return

        # Update Step
        self.pf.update(observations, self.landmarks, self.measurement_noise)
        
        # Resampling Step
        self.pf.resample()
        
        # Note: We already publish in odom_callback (which runs at high rate).
        # We could also publish here.
        
    def publish_estimate(self, timestamp):
        est_state = self.pf.estimate_pose()
        
        msg = Odometry()
        msg.header.stamp = timestamp
        msg.header.frame_id = "map"
        msg.child_frame_id = "robot_estimated"
        
        msg.pose.pose.position.x = est_state[0]
        msg.pose.pose.position.y = est_state[1]
        msg.pose.pose.position.z = 0.0
        
        msg.pose.pose.orientation = self.yaw_to_quat(est_state[2])
        
        # Set covariance (optional, could estimate from particles)
        # Using a fixed value or small value for now
        msg.pose.covariance[0] = 0.1
        msg.pose.covariance[7] = 0.1
        msg.pose.covariance[35] = 0.05
        
        self.est_pub.publish(msg)

    def publish_cloud(self, timestamp):
        msg = PoseArray()
        msg.header.stamp = timestamp
        msg.header.frame_id = "map"
        
        # Downsample if too many for visualization?
        # Just publish all for now
        for i in range(len(self.pf.particles)):
            pose = Pose()
            pose.position.x = self.pf.particles[i, 0]
            pose.position.y = self.pf.particles[i, 1]
            pose.orientation = self.yaw_to_quat(self.pf.particles[i, 2])
            msg.poses.append(pose)
            
        self.cloud_pub.publish(msg)

    def yaw_to_quat(self, yaw):
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = math.sin(yaw / 2.0)
        q.w = math.cos(yaw / 2.0)
        return q

def main(args=None):
    rclpy.init(args=args)
    node = PFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
