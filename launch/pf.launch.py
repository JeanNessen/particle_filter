import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg_share = get_package_share_directory('particle_filter')
    landmarks_file = os.path.join(pkg_share, 'data', 'landmarks.csv')

    return LaunchDescription([
        DeclareLaunchArgument(
            'num_particles',
            default_value='100',
            description='Number of particles'),
        DeclareLaunchArgument(
            'landmarks_file',
            default_value=landmarks_file,
            description='Path to landmarks CSV file'),
        
        Node(
            package='particle_filter',
            executable='pf_node',
            name='pf_node',
            output='screen',
            parameters=[{
                'num_particles': LaunchConfiguration('num_particles'),
                'landmarks_file': LaunchConfiguration('landmarks_file'),
                'x_min': -20.0,
                'x_max': 20.0,
                'y_min': -20.0,
                'y_max': 20.0,
            }]
        )
    ])
