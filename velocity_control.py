"Os teus logs dão material para uma explicação em dois níveis: o que se mediu, e o mecanismo provável. O mecanismo é um modelo meu, que encaixa nos números, mas não está provado. No relatório convém apresentá-lo como interpretação.O que se mediu (C1, lei fechada, Kp​=2.5, /ufactory/joint_states)α˙=0.4 rad/sα˙=π/2 rad/sVelocidade da ferramenta20 mm/s78.5 mm/srho (raio medido)49.3–50.3 mmcerca de 32–35 mmer​no máximo cerca de ±0.7 mmcerca de −15 a −18 mmez​até 0.3 mmaté 0.7 mm∣es​∣ (erro de seguimento)cerca de 6 mmcerca de 27–30 mmCom α˙=0.4, o círculo sai com os 10 cm de diâmetro e cumpre o limite de 4 mm do robô (P3.3).  Com α˙=π/2, o diâmetro medido pela cinemática direta fica à volta de 6.5 a 7 cm. Quando escreves «35», confirmo que te referes ao raio de cerca de 35 mm e não a um diâmetro de 3.5 cm: se não, diz-me." """Labwork 3 - velocity control of the UFACTORY Lite 6 along a circle, as a ROS 2 node.


THIS IS THE ONLY FILE YOU EDIT IN LABWORK 3.


Implement the following, replacing every ``raise NotImplementedError``:


    Part A - the task
        circle_reference(t, c, r, alpha_dot)      desired pose and velocity at time t


    Part B - the control
        jacobian(q)                               the 6x6 Jacobian of {6} in {0}
        open_loop_step(q, V_d)                    joint velocities, open loop
        closed_loop_step(q, T_d, V_d, kp)         joint velocities, closed loop
        VelocityNode                              the node that moves the arm


    The constants KP, DT, QDOT_MAX and SIGMA_MIN below are chosen by the group
    (Part B and analysis E.2).


Run the node with ``ros2 run lite6_velocity vel_node`` (in Gazebo add
``--ros-args -p use_sim_time:=true``).


``pose_error``, ``rotation_vector``, ``load_circle``, ``JOINT_NAMES``,
``TRAJECTORY_TOPIC`` and ``main`` below are PROVIDED: already implemented, do
not edit them.


Keep the function and class names, arguments and return types exactly as they
are: the instructor's grader uses them by name.


Conventions - those of Labworks 1 and 2:


    * Frame {0} coincides with the ROS frame ``link_base``; frame {6} with
      ``link_eef``.
    * Joint angles in RADIANS, in the controller's convention, as published on
      /joint_states; joint velocities in rad/s.
    * Lengths in METRES, linear velocities in m/s, angular velocities in rad/s,
      time in seconds.


Allowed imports: ``numpy`` and ``math`` for the maths; ``forward_kinematics``
from your own Labwork 1 and ``inverse_kinematics`` and ``select_solution``
from your own Labwork 2 (already imported below); and, for the node,
``rclpy``, ``sensor_msgs``, ``geometry_msgs``, ``std_msgs``,
``trajectory_msgs`` and ``builtin_interfaces`` (already imported below).
Nothing else - no MoveIt, no kinematics library, no URDF parser, no tf.
"""


import math
import os


import numpy as np


from lite6_kinematics.forward_kinematics import forward_kinematics
from lite6_kinematics.inverse_kinematics import inverse_kinematics


try:
    import rclpy
    from builtin_interfaces.msg import Duration
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
except ImportError:         # the maths also runs without ROS
    rclpy = None
    Node = object


JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
BASE_FRAME = 'link_base'
TRAJECTORY_TOPIC = '/lite6_traj_controller/joint_trajectory'


# --- chosen by the group (Part B, analysis E.2): replace each None ------------
KP = 10.0         # 1/s   gain of the closed loop
DT = 0.1            # s     control period
QDOT_MAX = 0.9      # rad/s largest joint velocity the node may command   sim 0.5
SIGMA_MIN = 0.01      # smallest singular value of J below which the node stops



# =============================================================================
# PROVIDED - do not edit
# =============================================================================
def rotation_vector(R) -> np.ndarray:
    """Rotation vector phi(R) = theta * u of a 3x3 rotation matrix.


    u is the unit axis of the rotation and theta in [0, pi] its angle, so the
    result has norm theta; the zero vector for the identity. Expressed in the
    frame in which R is expressed.
    """
    R = np.asarray(R, dtype=float)
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)                   # sin(theta)
    c = 0.5 * (np.trace(R) - 1.0)           # cos(theta)
    theta = math.atan2(s, c)
    if s > 1e-6 or (s > 0.0 and c > 0.0):
        return (theta / s) * v
    if c > 0.0:                             # R is the identity
        return v
    M = 0.5 * (R + np.eye(3))               # theta = pi: R = 2 u u^T - I
    i = int(np.argmax(np.diag(M)))
    u = M[:, i] / math.sqrt(M[i, i])
    return math.pi * u



def pose_error(T_c, T_d) -> np.ndarray:
    """Error between a current pose T_c and a desired pose T_d, both (4, 4) in {0}.


    Returns the (6,) array [p_d - p_c ; phi(R_d R_c^T)]: the vector from the
    current to the desired position (m), then the rotation vector (rad) of the
    rotation that takes the current orientation to the desired one, expressed
    in {0}.
    """
    T_c = np.asarray(T_c, dtype=float)
    T_d = np.asarray(T_d, dtype=float)
    e = np.zeros(6)
    e[:3] = T_d[:3, 3] - T_c[:3, 3]
    e[3:] = rotation_vector(T_d[:3, :3] @ T_c[:3, :3].T)
    return e



def load_circle(name):
    """(c, r) of circle ``name`` in config/lw3_circles.yaml: centre (3,) in m, radius in m."""
    import yaml
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('lite6_velocity'), 'config', 'lw3_circles.yaml')
    except Exception:       # outside ROS: the source tree
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'config', 'lw3_circles.yaml')
    with open(path) as f:
        circles = yaml.safe_load(f)['circles']
    if name not in circles:
        raise KeyError(f'circle {name!r} is not in {path}: {sorted(circles)}')
    return np.asarray(circles[name]['center'], dtype=float), float(circles[name]['radius'])



# =============================================================================
# Part A - the task
# =============================================================================
def circle_reference(t, c, r, alpha_dot):
    """Desired pose and velocity of {6} at time t on the circle of Part A.


    Args:
        t:         time since the start of the circle (s).
        c:         (3,) centre of the circle in {0} (m).
        r:         radius (m).
        alpha_dot: angular rate of the point on the circle (rad/s).


    Returns:
        (T_d, V_d): T_d the (4, 4) desired pose of {6} in {0}; V_d the (6,)
        desired velocity [v; w] in {0}: v (m/s) the linear velocity of the
        origin of {6}, w (rad/s) its angular velocity.
    """
    # TODO (LW3, Part A)
    c = np.asarray(c, dtype=float)


    alpha = alpha_dot * t
    pi = math.pi
    T_d = np.array([
        [1.0, 0.0,          0.0,            c[0] + r * math.cos(alpha)],
        [0.0, math.cos(pi), math.sin(pi), c[1] + r * math.sin(alpha)],
        [0.0, math.sin(pi), math.cos(pi), c[2]],
        [0.0, 0.0,          0.0, 1.0],
    ])


    V_d = np.array([
        -r * alpha_dot * math.sin(alpha),  #derivada da posicao
         r * alpha_dot * math.cos(alpha),
         0.0,
         0.0,
         0.0,
         0.0,
    ])


    return T_d, V_d



# =============================================================================
# Part B - the control
# =============================================================================
def jacobian(q) -> np.ndarray:
    """The Jacobian J(q) of {6}, expressed in {0}.


    Args:
        q: six joint angles (rad), order joint1..joint6.


    Returns:
        (6, 6) array J such that, for the joint velocities dq (rad/s),
        [v; w] = J(q) @ dq, where v (rows 0-2) is the linear velocity (m/s) of
        the origin of {6} and w (rows 3-5) its angular velocity (rad/s), both
        expressed in {0}. How J is obtained is the group's choice.
    """
    # TODO (LW3, Part B)
    h = 1e-6


    q = np.asarray(q, dtype=float)
    T_current = forward_kinematics(q)


    J = np.zeros((6, 6), dtype=float)


    for i in range(6):
        q_shifted = q.copy()
        q_shifted[i] += h


        T_shifted = forward_kinematics(q_shifted)


        J[:, i] = pose_error(T_current, T_shifted) / h


    return J



def open_loop_step(q, V_d) -> np.ndarray:
    """Joint velocities of the open-loop law of Part B.


    Args:
        q:   six joint angles (rad), the current configuration.
        V_d: (6,) desired velocity [v; w] in {0} (m/s, rad/s).


    Returns:
        (6,) joint velocities (rad/s).
    """
    # TODO (LW3, Part B)
    J = jacobian(q)
    V_d = np.asarray(V_d, dtype=float)


    return np.linalg.solve(J, V_d)


def closed_loop_step(q, T_d, V_d, kp) -> np.ndarray:
    """Joint velocities of the closed-loop law of Part B.


    Args:
        q:   six joint angles (rad), the current configuration.
        T_d: (4, 4) desired pose of {6} in {0}.
        V_d: (6,) desired velocity [v; w] in {0} (m/s, rad/s).
        kp:  gain (1/s).


    Returns:
        (6,) joint velocities (rad/s). The error is pose_error(), which is
        provided.
    """
    # TODO (LW3, Part B)
    J = jacobian(q)


    T_current = forward_kinematics(q)
    error = pose_error(T_current, T_d)


    V_d = np.asarray(V_d, dtype=float)
    V_command = V_d + kp * error


    return np.linalg.solve(J, V_command)


# =============================================================================
# Part B - the node
# =============================================================================
class VelocityNode(Node):
    """Moves the end-effector along a circle by velocity control.


    ROS parameters (name, default):
        circle      'C1'        a circle of config/lw3_circles.yaml (load_circle())
        center      [0, 0, 0]   centre (m) of a circle of the group's own; used,
        radius      0.0         with radius (m), when radius > 0
        alpha_dot   pi/2        rad/s
        law         'closed'    'open' or 'closed'
        kp          KP          1/s
        dt          DT          s, the control period
        laps        3
        qdot_max    QDOT_MAX    rad/s
        sigma_min   SIGMA_MIN
        start_time  5.0         s, duration of the motion to the start of the circle


    Subscribes   /joint_states         sensor_msgs/JointState (joints picked by name)
    Publishes    TRAJECTORY_TOPIC      trajectory_msgs/JointTrajectory
                 /lite6_vel/reference  geometry_msgs/PoseStamped, frame BASE_FRAME
                 /lite6_vel/status     std_msgs/String, durability TRANSIENT_LOCAL


    Behaviour, with every time taken from the node's clock:
        1. When the first joint angles are received, it selects, with the
           group's Labwork 2 functions, the solution for the start of the
           circle (t = 0) nearest to the current angles, sends it as a
           trajectory of one point reached in start_time, and publishes the
           status 'moving_to_start'. With no executable solution it publishes
           'unreachable' and does nothing more.
        2. Once start_time has elapsed and every joint is within 1e-2 rad of
           that solution, it publishes 'running'; t = 0 is that instant.
        3. Every dt seconds, with q the latest angles received on
           /joint_states: it publishes T_d(t) on /lite6_vel/reference;
           if the smallest singular value of jacobian(q) is below sigma_min it
           publishes 'singular' and stops; it computes the joint velocities
           dq with the law chosen; if any |dq_i| exceeds qdot_max it publishes
           'too_fast' and stops; otherwise it sends q + dt * dq as a trajectory
           of one point reached in dt.
        4. After laps full turns of the circle it publishes 'done' and stops.
    Stopping means sending nothing more: the controller holds the last target.
    """


    def __init__(self):
        super().__init__('vel_node')


        # Parameters
        self.declare_parameter('circle', 'C1')
        self.declare_parameter('center', [0.0, 0.0, 0.0])
        self.declare_parameter('radius', 0.0)
        self.declare_parameter('alpha_dot', math.pi/2)
        self.declare_parameter('law', 'closed')
        self.declare_parameter('kp', KP)
        self.declare_parameter('dt', DT)
        self.declare_parameter('laps', 1)
        self.declare_parameter('qdot_max', QDOT_MAX)
        self.declare_parameter('sigma_min', SIGMA_MIN)
        self.declare_parameter('start_time', 5.0)


        self.circle_name = str(self.get_parameter('circle').value)
        self.alpha_dot = float(self.get_parameter('alpha_dot').value)
        self.law = str(self.get_parameter('law').value)
        self.kp = float(self.get_parameter('kp').value)
        self.dt = float(self.get_parameter('dt').value)
        self.laps = int(self.get_parameter('laps').value)
        self.qdot_max = float(self.get_parameter('qdot_max').value)
        self.sigma_min = float(self.get_parameter('sigma_min').value)
        self.start_time = float(self.get_parameter('start_time').value)


        radius = float(self.get_parameter('radius').value)


        if radius > 0.0:
            self.center = np.asarray(
                self.get_parameter('center').value,
                dtype=float,
            )
            self.radius = radius
        else:
            self.center, self.radius = load_circle(self.circle_name)


        self._validate_parameters()


        self.total_time = (
            self.laps * 2.0 * math.pi / abs(self.alpha_dot)
        )


        # Internal state
        self.current_q = None
        self.q_start = None
        self.move_started_at = None
        self.circle_started_at = None
        self.state = 'waiting_for_joints'


        # Publishers
        status_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )


        self.status_pub = self.create_publisher(
            String,
            '/lite6_vel/status',
            status_qos,
        )


        self.reference_pub = self.create_publisher(
            PoseStamped,
            '/lite6_vel/reference',
            10,
        )


        self.trajectory_pub = self.create_publisher(
            JointTrajectory,
            TRAJECTORY_TOPIC,
            10,
        )


        # Subscription
        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.on_joint_state,
            10,
        )


        # Timer uses the node's clock.
        self.timer = self.create_timer(
            self.dt,
            self.on_timer,
            clock=self.get_clock(),
        )


        self._set_status('waiting_for_joints')


    def _validate_parameters(self):
        values = np.array([
            self.alpha_dot,
            self.kp,
            self.dt,
            self.qdot_max,
            self.sigma_min,
            self.start_time,
            self.radius,
        ])


        if not np.all(np.isfinite(values)):
            raise ValueError('Os parâmetros devem ser finitos.')


        if self.center.shape != (3,):
            raise ValueError('center deve ter três coordenadas.')


        if not np.all(np.isfinite(self.center)):
            raise ValueError('center deve conter valores finitos.')


        if self.radius <= 0.0:
            raise ValueError('O raio deve ser positivo.')


        if self.alpha_dot == 0.0:
            raise ValueError('alpha_dot não pode ser zero.')


        if self.law not in ('open', 'closed'):
            raise ValueError("law deve ser 'open' ou 'closed'.")


        if self.kp < 0.0:
            raise ValueError('kp não pode ser negativo.')


        if self.dt <= 0.0:
            raise ValueError('dt deve ser positivo.')


        if self.laps <= 0:
            raise ValueError('laps deve ser positivo.')


        if self.qdot_max <= 0.0:
            raise ValueError('qdot_max deve ser positivo.')


        if self.sigma_min <= 0.0:
            raise ValueError('sigma_min deve ser positivo.')


        if self.start_time <= 0.0:
            raise ValueError('start_time deve ser positivo.')


    def _set_status(self, state):
        self.state = state


        msg = String()
        msg.data = state
        self.status_pub.publish(msg)


        self.get_logger().info(f'State: {state}')


    def _stop(self, state, reason=None):
        self.timer.cancel()
        self._set_status(state)


        if reason is not None:
            self.get_logger().warning(reason)


        # No more trajectory targets are sent.


    def on_joint_state(self, msg):
        positions = dict(zip(msg.name, msg.position))


        if not all(name in positions for name in JOINT_NAMES):
            return


        q = np.array(
            [positions[name] for name in JOINT_NAMES],
            dtype=float,
        )


        if not np.all(np.isfinite(q)):
            return


        self.current_q = q


    def _send_target(self, q_target, duration, velocities=None):
        duration_ns = max(1, int(round(duration * 1e9)))
        seconds, nanoseconds = divmod(duration_ns, 1_000_000_000)


        point = JointTrajectoryPoint()
        point.positions = np.asarray(q_target, dtype=float).tolist()


        if velocities is not None:
            point.velocities = np.asarray(velocities, dtype=float).tolist()


        point.time_from_start = Duration(
            sec=int(seconds),
            nanosec=int(nanoseconds),
        )


        trajectory = JointTrajectory()
        trajectory.joint_names = list(JOINT_NAMES)
        trajectory.points = [point]


        self.trajectory_pub.publish(trajectory)


    def _publish_reference(self, T_d, stamp):
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = BASE_FRAME


        msg.pose.position.x = float(T_d[0, 3])
        msg.pose.position.y = float(T_d[1, 3])
        msg.pose.position.z = float(T_d[2, 3])


        # The reference always has R_d = Rx(pi).
        msg.pose.orientation.x = 1.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = 0.0
        msg.pose.orientation.w = 0.0


        self.reference_pub.publish(msg)


    def _move_to_start(self):
        T_start, _ = circle_reference(
            0.0,
            self.center,
            self.radius,
            self.alpha_dot,
        )


        # Primeira tentativa: configuração atualmente medida.
        q_solution, status, n_iter = inverse_kinematics(
            T_start,
            self.current_q.copy(),
        )


        # Segunda tentativa: estimativa numérica não nula.
        if status != 'converged':
            self.get_logger().warning(
                f'IK a partir das juntas atuais: {status}. '
                'A tentar uma estimativa inicial alternativa.'
            )


            q_seed = np.deg2rad([
                0.0, 30.0, 60.0, 0.0, 60.0, 0.0,
            ])


            q_solution, status, n_iter = inverse_kinematics(
                T_start,
                q_seed,
            )


        q_solution = np.asarray(q_solution, dtype=float)


        if (
            status != 'converged'
            or q_solution.shape != (6,)
            or not np.all(np.isfinite(q_solution))
        ):
            self._stop(
                'unreachable',
                f'IK inicial: {status}, após {n_iter} iterações. '
                'A falha de Newton não prova que a pose '
                'seja inalcançável.',
            )
            return


        self.q_start = q_solution.copy()


        self.get_logger().info(
            'Solução inicial [graus]: '
            + np.array2string(
                np.rad2deg(self.q_start),
                precision=3,
                suppress_small=True,
            )
        )


        self.move_started_at = self.get_clock().now()
        self._set_status('moving_to_start')


        self._send_target(
            self.q_start,
            self.start_time,
        )


    def on_timer(self):
        if self.current_q is None:
            return


        if self.state == 'waiting_for_joints':
            # Wait until a trajectory subscriber is discovered.
            if self.trajectory_pub.get_subscription_count() == 0:
                return


            self._move_to_start()
            return


        now = self.get_clock().now()


        if self.state == 'moving_to_start':
            elapsed = (
                now - self.move_started_at
            ).nanoseconds * 1e-9


            reached = np.all(
                np.abs(self.current_q - self.q_start) < 1e-2
            )


            if elapsed < self.start_time or not reached:
                return


            self.circle_started_at = now
            self._set_status('running')


        if self.state != 'running':
            return


        t = (
            now - self.circle_started_at
        ).nanoseconds * 1e-9


        if t >= self.total_time:
            self._stop('done')
            return


        T_d, V_d = circle_reference(
            t,
            self.center,
            self.radius,
            self.alpha_dot,
        )


        self._publish_reference(T_d, now.to_msg())


        q = self.current_q.copy()
        J = jacobian(q)


        if not np.all(np.isfinite(J)):
            self._stop(
                'singular',
                'Jacobiano com valores não finitos.',
            )
            return


        try:
            singular_values = np.linalg.svd(
                J,
                compute_uv=False,
            )
        except np.linalg.LinAlgError:
            self._stop(
                'singular',
                'Falha no cálculo dos valores singulares.',
            )
            return


        sigma = float(singular_values[-1])


        if sigma < self.sigma_min:
            self._stop(
                'singular',
                f'sigma={sigma:.6g} < '
                f'sigma_min={self.sigma_min:.6g}',
            )
            return


        try:
            if self.law == 'open':
                dq = open_loop_step(q, V_d)
            else:
                dq = closed_loop_step(
                    q,
                    T_d,
                    V_d,
                    self.kp,
                )
        except np.linalg.LinAlgError:
            self._stop(
                'singular',
                'Falha na resolução do sistema com J.',
            )
            return


        if not np.all(np.isfinite(dq)):
            self._stop(
                'too_fast',
                'Velocidades calculadas não finitas.',
            )
            return


        largest_speed = float(np.max(np.abs(dq)))

        # e = pose_error(forward_kinematics(q), T_d)
        # p = forward_kinematics(q)[:3, 3]
        # rho = math.hypot(p[0] - self.center[0], p[1] - self.center[1])
        #
        # self.get_logger().info(
        #     f't={t:.2f} rho={rho*1e3:.1f} mm '
        #     f'e_z={(p[2]-self.center[2])*1e3:.1f} mm '
        #     f'|ep|={np.linalg.norm(e[:3])*1e3:.1f} mm '
        #     f'max|dq|={largest_speed:.3f} sigma={sigma:.3f}'
        # )


        if largest_speed > self.qdot_max:
            self._stop(
                'too_fast',
                f'max|dq|={largest_speed:.6f} rad/s > '
                f'qdot_max={self.qdot_max:.6f} rad/s',
            )
            return
        q_target = q + self.dt * dq


        self._send_target(
            q_target,
            self.dt,
        )


def main(args=None):
    """PROVIDED. Entry point of ``ros2 run lite6_velocity vel_node``."""
    if rclpy is None:
        raise RuntimeError('ROS 2 (rclpy) is not available')
    rclpy.init(args=args)
    node = VelocityNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()



if __name__ == '__main__':
    main()

