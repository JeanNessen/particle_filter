import numpy as np

class ParticleFilter:
    def __init__(self, num_particles, x_min, x_max, y_min, y_max):
        self.num_particles = num_particles
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        
        # Initialize particles: [x, y, theta]
        self.particles = np.zeros((num_particles, 3))
        self.weights = np.ones(num_particles) / num_particles
        
        # Initialize uniformly
        self.initialize_uniform()
        
    def initialize_uniform(self):
        self.particles[:, 0] = np.random.uniform(self.x_min, self.x_max, self.num_particles)
        self.particles[:, 1] = np.random.uniform(self.y_min, self.y_max, self.num_particles)
        self.particles[:, 2] = np.random.uniform(-np.pi, np.pi, self.num_particles)
        self.weights = np.ones(self.num_particles) / self.num_particles

    def predict(self, dt, v, w, std_v, std_w):
        """
        Motion update using odometry model.
        v: linear velocity
        w: angular velocity
        std_v: noise standard deviation for linear velocity
        std_w: noise standard deviation for angular velocity
        """
        if dt < 1e-6:
            return

        # Add noise to control inputs
        # We add noise to the control inputs (v, w) for each particle
        # or we can propagate with noise on the resulting pose.
        # Standard approach: Sample velocities from Gaussian
        
        v_noisy = v + np.random.normal(0, std_v, self.num_particles)
        w_noisy = w + np.random.normal(0, std_w, self.num_particles)
        
        theta = self.particles[:, 2]
        
        # Avoid division by zero for small w, but here we can just use simple Euler for small dt
        # x' = x + v * cos(theta) * dt
        # y' = y + v * sin(theta) * dt
        # theta' = theta + w * dt
        
        # Improved motion model (Runge-Kutta integration or exact arc)
        # For small dt, Euler is fine.
        
        self.particles[:, 0] += v_noisy * np.cos(theta) * dt
        self.particles[:, 1] += v_noisy * np.sin(theta) * dt
        self.particles[:, 2] += w_noisy * dt
        
        # Normalize angles
        self.particles[:, 2] = (self.particles[:, 2] + np.pi) % (2 * np.pi) - np.pi

    def update(self, observations, landmarks_map, std_obs):
        """
        Measurement update.
        observations: list of (id, x_local, y_local)
        landmarks_map: dict {id: (x_global, y_global)}
        std_obs: standard deviation of measurement noise
        """
        if not observations:
            return

        # Reset weights (we will re-calculate them)
        # We work with log weights to avoid underflow
        # But simpler implementation: just multiply likelihoods
        
        # Initialize weights to 1.0
        new_weights = np.ones(self.num_particles)
        
        # Precompute constants
        obs_variance = std_obs ** 2
        normalization = 1.0 / (2 * np.pi * obs_variance)
        
        for obs_id, obs_x, obs_y in observations:
            if obs_id not in landmarks_map:
                continue
                
            lm_x_global, lm_y_global = landmarks_map[obs_id]
            
            # For all particles, predict measurement
            # Transform global landmark to particle frame
            # R^T * (p_l - p_p)
            
            dx = lm_x_global - self.particles[:, 0]
            dy = lm_y_global - self.particles[:, 1]
            theta = self.particles[:, 2]
            
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            
            pred_x = cos_theta * dx + sin_theta * dy
            pred_y = -sin_theta * dx + cos_theta * dy
            
            # Calculate error
            error_x = obs_x - pred_x
            error_y = obs_y - pred_y
            
            dist_sq = error_x**2 + error_y**2
            
            # Gaussian likelihood
            likelihood = normalization * np.exp(-dist_sq / (2 * obs_variance))
            
            # Update weights
            new_weights *= likelihood
            
        self.weights *= new_weights
        
        # Normalize weights
        sum_weights = np.sum(self.weights)
        if sum_weights > 0:
            self.weights /= sum_weights
        else:
            # If all weights are zero, re-initialize uniformly or keep previous (bad state)
            # Or add small epsilon
            self.weights = np.ones(self.num_particles) / self.num_particles

    def resample(self):
        """
        Low variance resampling
        """
        new_particles = np.zeros_like(self.particles)
        
        # Stochastic Universal Sampling
        step = 1.0 / self.num_particles
        r = np.random.uniform(0, step)
        c = self.weights[0]
        i = 0
        
        for m in range(self.num_particles):
            U = r + m * step
            while U > c and i < self.num_particles - 1:
                i += 1
                c += self.weights[i]
            new_particles[m] = self.particles[i]
            
        self.particles = new_particles
        self.weights = np.ones(self.num_particles) / self.num_particles

    def estimate_pose(self):
        """
        Compute weighted mean pose
        """
        x = np.sum(self.particles[:, 0] * self.weights)
        y = np.sum(self.particles[:, 1] * self.weights)
        
        # Circular mean for orientation
        sin_sum = np.sum(np.sin(self.particles[:, 2]) * self.weights)
        cos_sum = np.sum(np.cos(self.particles[:, 2]) * self.weights)
        theta = np.arctan2(sin_sum, cos_sum)
        
        return np.array([x, y, theta])
