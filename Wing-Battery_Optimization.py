import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.integrate import cumulative_trapezoid
from mpl_toolkits.mplot3d import Axes3D

# ==============================================================================
# 0. GLOBAL CONFIGURATION & CONFIGURABLE VARIABLES
# ==============================================================================
# Battery Cell Specifications
SERIES_CELLS_NS = 96         # Number of series cells
CELL_NOMINAL_VOLTAGE = 3.6   # V
CELL_CAPACITY_AH = 5.0       # Ah
CELL_WEIGHT = 0.07           # kg
CELL_UNIT_COST = 5.00        # $
WEIGHT_SCALING_FACTOR = 1.25 # Structural overhead multiplier for battery packaging

# Aircraft Performance Targets
CRUISE_SPEED_MS = 60.0       # m/s
CRUISE_PWR_WT = 0.0667       # kW/kg required during cruise phase
HOVER_PWR_WT = 0.12          # kW/kg required during vertical hover phase
HOVER_TIME_MIN = 5.0         # min (Total hover allowance)
MAX_MTOW_LIMIT = 438.0       # kg (Regulatory / structural limit)

# Quality Function Deployment (QFD) HOQ Target Sizing Weights
# FIX: Centralized global optimization levers mapped directly to the matrix execution engine
TIME_WEIGHTING_FACTOR = 0.60 # Importance factor for hitting the 30-min huddle target
COST_WEIGHTING_FACTOR = 0.20 # Importance factor for minimizing total budget
WEIGHT_WEIGHTING_FACTOR = 0.20 # Importance factor for minimizing structural MTOW

# Wing Planform Configuration
SPAN = 7.0                   # m (Total wingspan limit)
TAPER_RATIO = 1.0            # Uniform chord profile
WASHOUT_ANGLE_DEG = -2.0     # deg (Nose-down progressive wingtip twist)
DIHEDRAL_ANGLE_DEG = 2.0     # deg (Wing lateral dihedral angle)
CONTROL_SURFACE_END_Y = 1.75 # m (Inboard clean wing limit / control surface start)

# Aircraft Structural Mass Constants
FIXED_MASS = 250
# 115 (payload) + 22.3 (Main motor wiring) + 5 (avionics) + 10 (Misc Wiring and mounting) + 60 (fuselage/payload bay) + 10 (Tilt wing mechanism)  
# kg (Fuselage shell, avionics, payload proxy) --> voltage drop of about 0.3% through the length of the wire --> 2 gauge wiring

MOTOR_SPECIFIC_POWER = 3.487   # kW per kg of physical motor core
LANDING_GEAR_FRACTION = 0.045# 4.5% of total MTOW

# Blended Airfoil Configuration
ROOT_AIRFOIL_CODE = "25118"  # NACA code for root airfoil (18% thickness for structural depth)
TIP_AIRFOIL_CODE = "25112"   # NACA code for tip airfoil (12% thickness for low drag)

# 3D Concentrated Point Load (Propulsion System)
MOTOR_LOCATION_Y = SPAN * 0.5# m (Spanwise location of motor pod)
MOTOR_THRUST_N = 220.0 * 9.81# N (Vertical motor thrust)
MOTOR_WEIGHT_N = -10.0 * 9.81# N (Physical gravity pull of propulsion core)
MOTOR_DRAG_N = -300.0        # N (Chordwise drag pull of motor pod)

# Multidisciplinary Design Optimization (MDO) Sweeps
MESH_RESOLUTION = 20        # Number of spanwise stations for high-fidelity structural mesh
NP_SWEEP_MIN = 5             # Min parallel string count
NP_SWEEP_MAX = 25            # Max parallel string count
CHORD_SWEEP = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4] # Root Chords (m)

# Carbon Fiber Structural Limits
TARGET_STRESS_MPA = 120.0    # MPa (Carbon skin target stress limit, safety factored)
MIN_SKIN_THICKNESS = 0.0005  # m (0.5 mm manufacturing minimum gauge cutoff)
MAX_SKIN_THICKNESS = 0.025   # m (25 mm upper scaling limit)
MATERIAL_DENSITY = 1600.0    # kg/m^3 (Carbon fiber composite density)

# Powertrain & Cost Constants
PROPULSION_EFFICIENCY = 0.72     # Cruise efficiency factor
CARBON_FIBER_COST_PER_KG = 95.00 # Finished structure material cost ($/kg)

# --- MISSION ENGINEERING TARGETS ---
TARGET_FLIGHT_TIME = 30.0   
SCALE_DENOMINATOR  = 15.0   
COST_DENOMINATOR   = 5000.0 
WEIGHT_DENOMINATOR = 350.0  

# ==============================================================================
# 1. NACA 5-DIGIT COORDINATE GENERATOR
# ==============================================================================
def generate_naca_5digit_coords(code, num_points=120):
    t = float(code[3:]) / 100.0
    camber_type = code[:3]
    
    if camber_type == "230":
        r, k1 = 0.2025, 15.957
        reflex = False
    elif camber_type == "251":
        r, k1, k2_k1 = 0.4410, 3.191, 0.1355
        reflex = True
    else: 
        r, k1 = 0.2025, 15.957
        reflex = False
        
    theta = np.linspace(0, np.pi, num_points // 2 + 1)
    x = 0.5 * (1.0 - np.cos(theta))
    
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * (x**2) + 0.2843 * (x**3) - 0.1015 * (x**4))
    
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    
    if not reflex:
        mask1 = x <= r
        mask2 = x > r
        yc[mask1] = (k1 / 6.0) * (x[mask1]**3 - 3.0 * r * (x[mask1]**2) + r**2 * (3.0 - r) * x[mask1])
        dyc_dx[mask1] = (k1 / 6.0) * (3.0 * (x[mask1]**2) - 6.0 * r * x[mask1] + r**2 * (3.0 - r))
        yc[mask2] = (k1 * r**3 / 6.0) * (1.0 - x[mask2])
        dyc_dx[mask2] = np.full_like(x[mask2], -k1 * r**3 / 6.0)
    else:
        mask1 = x <= r
        mask2 = x > r
        yc[mask1] = (k1 / 6.0) * ((x[mask1] - r)**3 - k2_k1 * (1.0 - r)**3 * x[mask1] - r**3 * x[mask1] + r**3)
        dyc_dx[mask1] = (k1 / 6.0) * (3.0 * (x[mask1] - r)**2 - k2_k1 * (1.0 - r)**3 - r**3)
        yc[mask2] = (k1 / 6.0) * (k2_k1 * (x[mask2] - r)**3 - k2_k1 * (1.0 - r)**3 * x[mask2] - r**3 * x[mask2] + r**3)
        dyc_dx[mask2] = (k1 / 6.0) * (3.0 * k2_k1 * (x[mask2] - r)**2 - k2_k1 * (1.0 - r)**3 - r**3)
        
    theta_c = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta_c)
    yu = yc + yt * np.cos(theta_c)
    xl = x + yt * np.sin(theta_c)
    yl = yc - yt * np.cos(theta_c)
    
    return np.column_stack([
        np.concatenate([xu[::-1], xl[1:]]),
        np.concatenate([yu[::-1], yl[1:]])
    ])


# ==============================================================================
# 2. LOAD CLASSES
# ==============================================================================
class PointLoad:
    def __init__(self, location_y, fx=0.0, fy=0.0, fz=0.0, description="Load"):
        self.y = location_y  
        self.Fx = fx         
        self.Fy = fy         
        self.Fz = fz         
        self.desc = description

class DistributedLoad:
    def __init__(self, span_array, qx=None, qy=None, qz=None, description="Dist Load"):
        self.y = np.array(span_array, dtype=float)
        def to_safe_arr(val):
            if val is None or (np.isscalar(val) and val == 0):
                return np.zeros_like(self.y, dtype=float)
            arr = np.array(val, dtype=float)
            if arr.ndim == 0: 
                return np.full_like(self.y, arr, dtype=float)
            return arr
        self.qx = to_safe_arr(qx)
        self.qy = to_safe_arr(qy)
        self.qz = to_safe_arr(qz)
        self.desc = description


# ==============================================================================
# 3. WING STRUCTURE & STRESS SOLVER (Multi-Spar Shear Webs + Truncated Skin)
# ==============================================================================
class WingStructuralModel:
    def __init__(self, span, mtow, taper_ratio, material_density):
        self.span = span
        self.mtow = mtow
        self.taper_ratio = taper_ratio
        self.rho_mat = material_density
        
        self.num_stations = MESH_RESOLUTION  # High mesh density grid
        self.y_stations = np.linspace(0, span/2, self.num_stations) 
        
        self.chord_dist = np.zeros(self.num_stations)
        self.Iyy = np.zeros(self.num_stations)
        self.Izz = np.zeros(self.num_stations)
        self.cross_section_area = np.zeros(self.num_stations)
        
        self.shear_x = np.zeros(self.num_stations) 
        self.axial_y = np.zeros(self.num_stations) 
        self.shear_z = np.zeros(self.num_stations) 
        
        self.bending_moment_x = np.zeros(self.num_stations) 
        self.bending_moment_z = np.zeros(self.num_stations)
        self.bending_stress = np.zeros(self.num_stations)
        self.spar_fractions = [[] for _ in range(self.num_stations)] # ADD THIS LINE

    def _calc_polygon_properties(self, x, z):
        if (x[0] != x[-1]) or (z[0] != z[-1]):
            x, z = np.append(x, x[0]), np.append(z, z[0])
        cross = (x[:-1] * z[1:]) - (x[1:] * z[:-1])
        area = 0.5 * np.sum(cross)
        Qy = (1 / 6) * np.sum((z[:-1] + z[1:]) * cross) 
        Qz = (1 / 6) * np.sum((x[:-1] + x[1:]) * cross) 
        Iyy_origin = (1 / 12) * np.sum((z[:-1]**2 + z[:-1]*z[1:] + z[1:]**2) * cross)
        Izz_origin = (1 / 12) * np.sum((x[:-1]**2 + x[:-1]*x[1:] + x[1:]**2) * cross)
        return abs(area), abs(Qy), abs(Qz), abs(Iyy_origin), abs(Izz_origin)

    def generate_geometry(self, blended_coords_list, root_chord, skin_thickness_m, previous_wing=None):
        """
        Builds the physical compound planform wing stations.
        Dynamically calculates required spar count at EACH station based on 
        laminate skin buckling constraints and transverse shear flow limits.
        """
        # --- CONFIGURABLE MATRIX MATERIAL PROPERTIES ---
        spar_thickness_m = 0.002        # 2.0 mm carbon fiber vertical shear web walls
        control_surface_hinge = 0.75    # Structural bulkhead wall cutoff line
        
        E_modulus = 70e9                # Pa (Longitudinal Carbon Laminate modulus)
        nu = 0.3                        # Poisson's ratio of composite skin
        k_buckle = 4.0                  # Compressive edge-support buckling coefficient
        max_tau_allowable = 45e6        # 45 MPa matrix interlaminar shear limit
        
        for i, y_loc in enumerate(self.y_stations):
            if y_loc <= CONTROL_SURFACE_END_Y:
                local_chord = root_chord
            else:
                local_chord = root_chord - (root_chord * (1.0 - self.taper_ratio) * (y_loc - CONTROL_SURFACE_END_Y) / (self.span / 2.0 - CONTROL_SURFACE_END_Y))
            
            self.chord_dist[i] = local_chord
            raw_coords = blended_coords_list[i]
            
            # Formulate the flaperon structural truncation bulkhead wall
            if y_loc > CONTROL_SURFACE_END_Y:
                coords_chopped = np.copy(raw_coords)
                coords_chopped[coords_chopped[:, 0] > control_surface_hinge, 0] = control_surface_hinge
                ext_coords = coords_chopped
            else:
                ext_coords = raw_coords
                
            x_ext, z_ext = ext_coords[:, 0] * local_chord, ext_coords[:, 1] * local_chord
            
            # ==============================================================================
            # TWIN CHECK INTEGRATION MATRIX (THE DYNAMIC WEB CALCULATOR)
            # ==============================================================================
            if previous_wing is not None:
                # 1. Skin Buckling Constraint Check
                z_max = (local_chord * 0.15) / 2
                # Calculate compressive bending stress on outer laminate plies
                sigma_bending_actual = abs(previous_wing.bending_moment_x[i] / (previous_wing.Iyy[i] if previous_wing.Iyy[i] != 0 else 1e-10) * z_max)
                if sigma_bending_actual < 1e3: sigma_bending_actual = 1e3 # Safeguard division by zero
                
                # Solve for maximum unsupported panel width b
                max_b_buckle = skin_thickness_m * np.pi * np.sqrt((k_buckle * E_modulus) / (12.0 * (1.0 - nu**2) * sigma_bending_actual))
                W_torque_box = 0.55 * local_chord # Core structural box width spans 55% of chord
                n_spars_buckling = int(np.ceil(W_torque_box / max_b_buckle)) + 1
                
                # 2. Transverse Shear Flow Constraint Check
                # Determine local inner core section depth height
                h_station = (np.max(z_ext) - np.min(z_ext)) - 2.0 * skin_thickness_m
                if h_station < 1e-4: h_station = 1e-4
                
                n_spars_shear = int(np.ceil(abs(previous_wing.shear_z[i]) / (max_tau_allowable * spar_thickness_m * h_station)))
                
                # Force selection of the absolute critical bounding constraint limits
                num_webs = max(2, n_spars_buckling, n_spars_shear)
            else:
                # Iteration 1 fallback layout guess
                num_webs = 2
                
            # Limit upper ceiling to prevent infinite mesh array loops on unfeasible edge cases
            if num_webs > 8: num_webs = 8 
            
            # Generate the spanwise layout coordinates for this section's spar web count
            spar_x_fractions = np.linspace(0.20, 0.70, num_webs)
            self.spar_fractions[i] = spar_x_fractions # ADD THIS LINE
            # ==============================================================================
            
            # Step 3: Compute hollow skin properties
            centroid_z = np.mean(z_ext)
            x_int = np.copy(x_ext)
            z_int = np.where(z_ext > centroid_z, z_ext - skin_thickness_m, z_ext + skin_thickness_m)
            
            A_ext, Qy_ext, Qz_ext, Iyy_ext, Izz_ext = self._calc_polygon_properties(x_ext, z_ext)
            A_int, Qy_int, Qz_int, Iyy_int, Izz_int = self._calc_polygon_properties(x_int, z_int)
            
            A_skin = A_ext - A_int
            Qy_skin, Qz_skin = Qy_ext - Qy_int, Qz_ext - Qz_int
            Iyy_skin_origin, Izz_skin_origin = Iyy_ext - Iyy_int, Izz_ext - Izz_int
            
            # Step 4: Process the dynamic vertical shear web arrays
            A_spars = Qy_spars = Qz_spars = Iyy_spars_origin = Izz_spars_origin = 0.0
            half_idx = len(x_ext) // 2
            x_upper, z_upper = x_ext[:half_idx], z_ext[:half_idx]
            x_lower, z_lower = x_ext[half_idx:], z_ext[half_idx:]
            
            for spar_fraction in spar_x_fractions:
                if y_loc > CONTROL_SURFACE_END_Y and spar_fraction >= control_surface_hinge:
                    continue
                    
                x_spar_phys = spar_fraction * local_chord
                z_up_outer = np.interp(x_spar_phys, x_upper[::-1], z_upper[::-1])
                z_lo_outer = np.interp(x_spar_phys, x_lower, z_lower)
                
                z_up_int = z_up_outer - skin_thickness_m
                z_lo_int = z_lo_outer + skin_thickness_m
                spar_height = z_up_int - z_lo_int
                
                if spar_height > 0:
                    A_web = spar_thickness_m * spar_height
                    Iyy_web = (spar_thickness_m * spar_height**3) / 12.0
                    Izz_web = (spar_height * spar_thickness_m**3) / 12.0
                    web_cz = (z_up_int + z_lo_int) / 2.0
                    
                    A_spars += A_web
                    Qy_spars += A_web * web_cz
                    Qz_spars += A_web * x_spar_phys
                    Iyy_spars_origin += Iyy_web + (A_web * web_cz**2)
                    Izz_spars_origin += Izz_web + (A_web * x_spar_phys**2)

            # Step 5: Merge sections via Parallel Axis Theorem
            A_total = A_skin + A_spars
            if A_total == 0: A_total = 1e-10 
            
            c_x = (Qz_skin + Qz_spars) / A_total
            c_z = (Qy_skin + Qy_spars) / A_total
            
            Iyy_true = (Iyy_skin_origin + Iyy_spars_origin) - (A_total * c_z**2)
            Izz_true = (Izz_skin_origin + Izz_spars_origin) - (A_total * c_x**2)
            
            self.cross_section_area[i] = A_total
            self.Iyy[i] = Iyy_true
            self.Izz[i] = Izz_true

    def apply_loads(self, point_loads, distributed_loads):
        total_qx = np.zeros(self.num_stations)
        total_qy = np.zeros(self.num_stations)
        total_qz = np.zeros(self.num_stations)
        for d_load in distributed_loads:
            total_qx += np.interp(self.y_stations, d_load.y, d_load.qx)
            total_qy += np.interp(self.y_stations, d_load.y, d_load.qy)
            total_qz += np.interp(self.y_stations, d_load.y, d_load.qz)
            
        int_qx = cumulative_trapezoid(total_qx, self.y_stations, initial=0)
        int_qy = cumulative_trapezoid(total_qy, self.y_stations, initial=0)
        int_qz = cumulative_trapezoid(total_qz, self.y_stations, initial=0)
        
        self.shear_x = int_qx[-1] - int_qx
        self.axial_y = int_qy[-1] - int_qy
        self.shear_z = int_qz[-1] - int_qz
        
        for p in point_loads:
            idx = np.searchsorted(self.y_stations, p.y)
            if idx < len(self.y_stations):
                self.shear_x[:idx] += p.Fx
                self.axial_y[:idx] += p.Fy
                self.shear_z[:idx] += p.Fz
                
        int_vx = cumulative_trapezoid(self.shear_x, self.y_stations, initial=0)
        int_vz = cumulative_trapezoid(self.shear_z, self.y_stations, initial=0)
        self.bending_moment_z = int_vx[-1] - int_vx
        self.bending_moment_x = int_vz[-1] - int_vz

    def calculate_stresses(self):
        z_max = (self.chord_dist * 0.15) / 2  
        x_max = self.chord_dist / 2          
        safe_area = np.where(self.cross_section_area == 0, 1e-10, self.cross_section_area)
        safe_Iyy = np.where(self.Iyy == 0, 1e-10, self.Iyy) 
        safe_Izz = np.where(self.Izz == 0, 1e-10, self.Izz) 
        self.bending_stress = np.abs(self.axial_y / safe_area) + np.abs((self.bending_moment_x * z_max) / safe_Iyy) + np.abs((self.bending_moment_z * x_max) / safe_Izz)
        
    def get_total_weight(self):
        return np.trapezoid(self.cross_section_area, self.y_stations) * 2 * self.rho_mat


# ==============================================================================
# 4. AERODYNAMIC & DATA HELPERS
# ==============================================================================
def resample_airfoil(coords, num_points):
    diffs = np.diff(coords, axis=0)
    dist = np.cumsum(np.sqrt(np.sum(diffs**2, axis=1)))
    dist = np.insert(dist, 0, 0)
    new_dist = np.linspace(0, dist[-1], num_points)
    return np.column_stack([np.interp(new_dist, dist, coords[:, 0]), np.interp(new_dist, dist, coords[:, 1])])

def calculate_schrenk_lift(mtow_kg, span, root_chord, taper_ratio, y_stations, load_factor=5.0):
    total_lift_N = (mtow_kg * 9.81 * load_factor) / 2 
    semi_span = span / 2
    q_root_ell = (4 * total_lift_N) / (np.pi * semi_span)
    q_ell = q_root_ell * np.sqrt(np.clip(1 - (y_stations / semi_span)**2, 0, 1))
    local_chords = np.zeros_like(y_stations)
    for i, y in enumerate(y_stations):
        if y <= CONTROL_SURFACE_END_Y:
            local_chords[i] = root_chord
        else:
            local_chords[i] = root_chord - (root_chord * (1.0 - taper_ratio) * (y - CONTROL_SURFACE_END_Y) / (semi_span - CONTROL_SURFACE_END_Y))
    semi_wing_area = np.trapezoid(local_chords, y_stations)
    return (q_ell + (total_lift_N * (local_chords / semi_wing_area))) / 2

def get_airfoil_profile_drag(C_L):
    C_D0 = 0.0065 + 0.015 * (C_L - 0.3)**2
    if C_L > 1.3: C_D0 += 0.05 * (C_L - 1.3)**2 
    return C_D0

def calculate_analytical_drag(mtow_kg, span, wing_area, cruise_speed_ms, y_stations, chord_dist):
    dynamic_pressure = 0.5 * 1.225 * cruise_speed_ms**2
    C_L = (mtow_kg * 9.81) / (dynamic_pressure * wing_area)
    C_D_total = get_airfoil_profile_drag(C_L) + ((C_L**2) / (np.pi * (span**2 / wing_area) * 0.85))
    return -1 * (dynamic_pressure * chord_dist * C_D_total), C_L

def apply_washout(coords, y_loc, semi_span, washout_angle_deg):
    local_twist_rad = np.radians(washout_angle_deg * (y_loc / semi_span))
    cos_t, sin_t = np.cos(local_twist_rad), np.sin(local_twist_rad)
    dx = coords[:, 0] - 0.25
    dy = coords[:, 1]
    return np.column_stack([0.25 + dx * cos_t + dy * sin_t, -dx * sin_t + dy * cos_t])

def calculate_wing_area(root_chord, taper_ratio, span, control_surface_end_y):
    semi_span = span / 2.0
    return 2.0 * ((root_chord * control_surface_end_y) + (0.5 * (root_chord + (root_chord * taper_ratio)) * (semi_span - control_surface_end_y)))

def load_airfoil_data(filepath):
    return None


# ==============================================================================
# 5. FIXED INTERACTIVE STRESS, SPAR, & CUTOFF VISUALIZER
# ==============================================================================
def interactive_stress_viewer(wing, root_coords, tip_coords, opt_skin_th, config_title=""):
    """
    FIXED VISUALIZER: Locks the global viewport limits to a fixed physical world-scale.
    This eliminates the auto-zoom bug, allowing you to clearly see the trailing-edge
    cutoff engage past 1.75m and keeps spar sizes physically accurate.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    plt.subplots_adjust(bottom=0.25) 
    ax.set_aspect('equal', adjustable='datalim')
    
    annot = ax.annotate("", xy=(0,0), xytext=(20, 20), textcoords="offset points",
                        bbox=dict(boxstyle="round4", fc="w", ec="k", lw=1),
                        arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))
    annot.set_visible(False)

    station_idx = 0
    l_chord = wing.chord_dist[station_idx]
    y_start = wing.y_stations[station_idx]
    
    # 1. FIX: Calculate permanent viewing boundaries based on the largest unclipped root section
    max_chord = np.max(wing.chord_dist)
    root_rotated_template = apply_washout(root_coords, 0.0, wing.span/2, WASHOUT_ANGLE_DEG)
    x_max_lim = np.max(root_rotated_template[:, 0]) * max_chord
    x_min_lim = np.min(root_rotated_template[:, 0]) * max_chord
    z_max_lim = np.max(root_rotated_template[:, 1]) * max_chord
    z_min_lim = np.min(root_rotated_template[:, 1]) * max_chord
    
    # Add an engineering cushion padding so the airfoil borders never touch the edge of the window
    x_pad = (x_max_lim - x_min_lim) * 0.10
    z_pad = (z_max_lim - z_min_lim) * 0.40 # Extra vertical headroom for slider layout clearance
    
    # Force the window view to stay locked to these absolute physical world dimensions
    ax.set_xlim(x_min_lim - x_pad, x_max_lim + x_pad)
    ax.set_ylim(z_min_lim - z_pad, z_max_lim + z_pad)

    # Initial plot rendering
    eta = y_start / (wing.span / 2)
    blended = (1.0 - eta) * root_coords + eta * tip_coords
    rotated = apply_washout(blended, y_start, wing.span/2, WASHOUT_ANGLE_DEG)
    x_pts = rotated[:, 0] * l_chord
    z_pts = rotated[:, 1] * l_chord
    
    # === REPLACE THE INITIAL STRESS CALCULATION ===
    safe_Iyy = wing.Iyy[station_idx] if wing.Iyy[station_idx] != 0 else 1e-10
    safe_Izz = wing.Izz[station_idx] if wing.Izz[station_idx] != 0 else 1e-10
    
    # Combine vertical bending (lift/weight) and horizontal bending (thrust/drag)
    local_stresses = ((wing.bending_moment_x[station_idx] * z_pts) / safe_Iyy) + \
                     ((wing.bending_moment_z[station_idx] * x_pts) / safe_Izz)
    # ==============================================
    
    sc = ax.scatter(x_pts, z_pts, c=local_stresses, cmap='coolwarm', s=30, edgecolor='k', linewidth=0.5, zorder=3)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('Bending Stress (Pa)', rotation=270, labelpad=15)
    
    ax.set_title(f"{config_title}\nCross-Section Geometry at Span: {y_start:.2f} m")
    ax.set_xlabel("Chordwise X (m)")
    ax.set_ylabel("Thickness Z (m)")
    ax.grid(True, linestyle=':')

    ax_slider = plt.axes([0.15, 0.05, 0.65, 0.03]) 
    span_slider = Slider(ax=ax_slider, label='Span Station (m)', valmin=0.0, valmax=wing.span/2, valinit=0.0)

    def update(val):
        idx = (np.abs(wing.y_stations - val)).argmin()
        y_loc = wing.y_stations[idx]
        local_l_chord = wing.chord_dist[idx]
        
        # Clear previous frame's vertical spar lines safely
        for line in list(ax.lines):
            line.remove()
            
        local_eta = y_loc / (wing.span / 2)
        blended_mesh = (1.0 - local_eta) * root_coords + local_eta * tip_coords
        
        # 2. ENGAGE CUTOFF: Flat vertical bulkhead chopped clean at 75% chord
        if y_loc > CONTROL_SURFACE_END_Y:
            blended_mesh[blended_mesh[:, 0] > 0.75, 0] = 0.75
            
        rotated_mesh = apply_washout(blended_mesh, y_loc, wing.span/2, WASHOUT_ANGLE_DEG)
        new_x = rotated_mesh[:, 0] * local_l_chord
        new_z = rotated_mesh[:, 1] * local_l_chord
        
        # === REPLACE THE DYNAMIC STRESS CALCULATION ===
        s_Iyy = wing.Iyy[idx] if wing.Iyy[idx] != 0 else 1e-10
        s_Izz = wing.Izz[idx] if wing.Izz[idx] != 0 else 1e-10
        
        new_stresses = ((wing.bending_moment_x[idx] * new_z) / s_Iyy) + \
                       ((wing.bending_moment_z[idx] * new_x) / s_Izz)
        # ==============================================
        
        sc.set_offsets(np.c_[new_x, new_z])
        sc.set_array(new_stresses)
        
        # Map dynamic colorbar bounds to reflect stress shifts
        if np.max(np.abs(new_stresses)) > 0:
            sc.set_clim(vmin=np.min(new_stresses), vmax=np.max(new_stresses))
            
        # Draw the box-spars dynamically inside the stable viewport frame
        spar_x_fractions = wing.spar_fractions[idx] # CHANGE THIS LINE
        half_pt = len(blended_mesh) // 2
        tx, tz = blended_mesh[:half_pt, 0], blended_mesh[:half_pt, 1]
        bx, bz = blended_mesh[half_pt:, 0], blended_mesh[half_pt:, 1]
        
        for frac in spar_x_fractions:
            # If the wing structure terminates at 75%, do not attempt to draw the rear spar
            if y_loc > CONTROL_SURFACE_END_Y and frac >= 0.75:
                continue
            z_top_raw = np.interp(frac, tx[::-1], tz[::-1])
            z_bot_raw = np.interp(frac, bx, bz)
            
            # Offset the internal spar nodes by the optimized composite thickness boundary layer
            z_t_int = z_top_raw - (opt_skin_th / local_l_chord)
            z_b_int = z_bot_raw + (opt_skin_th / local_l_chord)
            
            # Pass endpoints through the rotation washout engine matrix
            nodes = apply_washout(np.array([[frac, z_t_int], [frac, z_b_int]]), y_loc, wing.span/2, WASHOUT_ANGLE_DEG)
            ax.plot(nodes[:, 0] * local_l_chord, nodes[:, 1] * local_l_chord, color='black', linewidth=3.0, linestyle='--', zorder=2)

        ax.set_title(f"{config_title}\nCross-Section Geometry at Span: {y_loc:.2f} m")
        # 3. FIX: Removed ax.relim() and ax.autoscale_view() to completely prevent camera zooming jumps
        fig.canvas.draw_idle()

    span_slider.on_changed(update)
    update(0.0) # Render frame zero initial spars on startup

    def hover(event):
        vis = annot.get_visible()
        if event.inaxes == ax:
            cont, ind = sc.contains(event)
            if cont:
                point_idx = ind["ind"][0]
                pos = sc.get_offsets()[point_idx]
                stress_val = sc.get_array()[point_idx]
                annot.xy = pos
                annot.set_text(f"X: {pos[0]:.3f}m, Z: {pos[1]:.3f}m\nStress: {stress_val / 1e6:.2f} MPa")
                annot.set_visible(True)
                fig.canvas.draw_idle()
            else:
                if vis:
                    annot.set_visible(False)
                    fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", hover)
    plt.show()


# ==============================================================================
# 6. MAIN EXECUTION (MDO Double-Sweep Target Optimization Study)
# ==============================================================================
if __name__ == "__main__":
    print("--- Starting AeroTrem Multidisciplinary Optimization (MDO) ---")
    
    # === INSERT CSV INITIALIZATION HERE ===
    import csv
    import os
    DATASET_PATH = "mdo_low_fidelity_data.csv"
    if not os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "root_chord", "n_p", "t_root", "t_tip",          # Inputs
                "final_CL", "final_CD", "alpha_req",             # Aero Outputs
                "wing_mass", "mtow", "max_stress", "utility"     # Structural/System Outputs
            ])
    # ======================================

    # Define thickness ranges to sweep
    t_root_sweep = [0.12, 0.15, 0.18]
    t_tip_sweep = [0.09, 0.12]
    
    root_coords_template = generate_naca_5digit_coords(ROOT_AIRFOIL_CODE, num_points=120)
    tip_coords_template = generate_naca_5digit_coords(TIP_AIRFOIL_CODE, num_points=120)
    
    # Build chord arrays matching the updated 500 element resolution
    temp_wing_stations = np.linspace(0, SPAN/2, MESH_RESOLUTION)
    blended_coords_span = []
    for y in temp_wing_stations:
        eta_val = y / (SPAN / 2.0)
        blended_mesh = (1.0 - eta_val) * root_coords_template + eta_val * tip_coords_template
        blended_coords_span.append(blended_mesh)

    best_overall_utility = -100.0  # Initialize below zero for penalty mapping tracking
    best_overall_Np = 0
    best_overall_chord = 0
    best_overall_wing = None
    best_overall_stats = {}

    np_sweep = list(range(NP_SWEEP_MIN, NP_SWEEP_MAX + 1))
    chord_sweep = CHORD_SWEEP

    X_grid, Y_grid = np.meshgrid(np_sweep, chord_sweep)
    Z_grid = np.zeros_like(X_grid, dtype=float)

    # === NEST THE LOOPS HERE ===
    for t_root in t_root_sweep:
        for t_tip in t_tip_sweep:
            
            # Dynamically build NACA codes and templates based on current thickness sweep values
            ROOT_AIRFOIL_CODE = f"251{int(t_root*100):02d}"
            TIP_AIRFOIL_CODE = f"251{int(t_tip*100):02d}"
            
            root_coords_template = generate_naca_5digit_coords(ROOT_AIRFOIL_CODE, num_points=120)
            tip_coords_template = generate_naca_5digit_coords(TIP_AIRFOIL_CODE, num_points=120)
            
            temp_wing_stations = np.linspace(0, SPAN/2, MESH_RESOLUTION)
            blended_coords_span = []
            for y in temp_wing_stations:
                eta_val = y / (SPAN / 2.0)
                blended_mesh = (1.0 - eta_val) * root_coords_template + eta_val * tip_coords_template
                blended_coords_span.append(blended_mesh)
                
            for i, root_chord in enumerate(chord_sweep):
                wing_area_m2 = calculate_wing_area(root_chord, TAPER_RATIO, SPAN, CONTROL_SURFACE_END_Y)
                
                print(f"\nEvaluating Chord: {root_chord:.2f}m (Planform Area: {wing_area_m2:.2f} m^2)")
                print(f"{'Np':<4} | {'Bat Mass':<9} | {'Wing Mass':<9} | {'MTOW':<7} | {'Skin(mm)':<9} | {'C_L':<6} | {'Flight(m)':<10} | {'Utility':<8}")
                print("-" * 85)
                
                for j, N_p in enumerate(np_sweep):
                    total_cells = SERIES_CELLS_NS * N_p
                    battery_mass = total_cells * CELL_WEIGHT * WEIGHT_SCALING_FACTOR
                    pack_energy_kwh = (total_cells * CELL_NOMINAL_VOLTAGE * CELL_CAPACITY_AH) / 1000.0
                    pack_cost = total_cells * CELL_UNIT_COST
                    
                    skin_thickness_m = 0.002 
                    converged = False
                    iteration = 1
                    final_CL = 0.0
                    relaxation_factor = 0.25 
                    previous_wing_state = None

                    while not converged and iteration < 60:
                        wing = WingStructuralModel(span=SPAN, mtow=100.0, taper_ratio=TAPER_RATIO, material_density=MATERIAL_DENSITY)
                        wing.generate_geometry(blended_coords_span, root_chord=root_chord, skin_thickness_m=skin_thickness_m, previous_wing=previous_wing_state)
                        
                        current_wing_mass = wing.get_total_weight()
                        temp_mtow = FIXED_MASS + battery_mass + current_wing_mass
                        req_hover_power = temp_mtow * HOVER_PWR_WT
                        new_motor_mass = req_hover_power / MOTOR_SPECIFIC_POWER
                        new_gear_mass = temp_mtow * LANDING_GEAR_FRACTION
                        
                        current_mtow = FIXED_MASS + battery_mass + new_motor_mass + new_gear_mass + current_wing_mass
                        
                        lift_array = calculate_schrenk_lift(current_mtow, SPAN, root_chord, TAPER_RATIO, wing.y_stations, load_factor=3.0)
                        drag_array, final_CL = calculate_analytical_drag(current_mtow, SPAN, wing_area_m2, CRUISE_SPEED_MS, wing.y_stations, wing.chord_dist)

                        wing_weight_dist = -1.0 * wing.cross_section_area * MATERIAL_DENSITY * 9.81

                        aero_load = DistributedLoad(wing.y_stations, qx=drag_array, qy=0.0, qz=lift_array)
                        weight_load = DistributedLoad(wing.y_stations, qx=0.0, qy=0.0, qz=wing_weight_dist)
                        # Thrust acts forward (+X) opposing drag (-X). Weight acts downward (-Z).
                        motor_load = PointLoad(location_y=MOTOR_LOCATION_Y, fx=(MOTOR_THRUST_N + MOTOR_DRAG_N), fy=0.0, fz=MOTOR_WEIGHT_N)
                        
                        wing.apply_loads([motor_load], [aero_load, weight_load])
                        wing.calculate_stresses()
                        
                        max_stress = np.max(wing.bending_stress)
                        stress_ratio = max_stress / (TARGET_STRESS_MPA * 1e6)
                        
                        target_thickness = skin_thickness_m * stress_ratio
                        target_thickness = np.clip(target_thickness, MIN_SKIN_THICKNESS, MAX_SKIN_THICKNESS) 
                        
                        if abs(target_thickness - skin_thickness_m) < 1e-6:
                            converged = True
                            wing_mass = current_wing_mass
                        else:
                            skin_thickness_m = skin_thickness_m + relaxation_factor * (target_thickness - skin_thickness_m)
                            iteration += 1
                        
                        previous_wing_state = wing
                    
                    if not converged: 
                        print(f"{N_p:<4} | [REJECT] Structural skin optimization did not converge")
                        continue
                    
                    rho = 1.225
                    dynamic_pressure = 0.5 * rho * CRUISE_SPEED_MS**2
                    aspect_ratio = SPAN**2 / wing_area_m2
                    
                    # Calculate Angle of Attack
                    cl_alpha_2d = 2.0 * np.pi  # Thin airfoil theory baseline (rad^-1)
                    e_oswald = 0.85
                    cl_alpha_3d = cl_alpha_2d / (1.0 + (cl_alpha_2d / (np.pi * aspect_ratio * e_oswald)))
                    alpha_zero_lift_deg = -1.5  # Approximate alpha_0 for NACA 251xx
                    optimal_alpha_deg = alpha_zero_lift_deg + np.degrees(final_CL / cl_alpha_3d)
                    
                    CD0 = get_airfoil_profile_drag(final_CL)
                    CDi = (final_CL**2) / (np.pi * aspect_ratio * 0.85)
                    CD_total = CD0 + CDi + 0.016 
                    
                    total_drag_N = dynamic_pressure * wing_area_m2 * CD_total
                    cruise_power_kw = (total_drag_N * CRUISE_SPEED_MS) / 1000.0 / PROPULSION_EFFICIENCY
                    
                    hover_energy_used = req_hover_power * (HOVER_TIME_MIN / 60.0)
                    available_cruise_energy = pack_energy_kwh - hover_energy_used
                    
                    # --- SOFT EVALUATION OF PERFORMANCE CONSTRAINTS ---
                    invalid_reason = None
                    if current_mtow > MAX_MTOW_LIMIT:
                        invalid_reason = f"Max MTOW Exceeded ({current_mtow:.1f} kg)"
                    elif final_CL > 1.3:
                        invalid_reason = f"Aerodynamic Stall (C_L = {final_CL:.2f})"
                    elif available_cruise_energy <= 0 or cruise_power_kw <= 0:
                        invalid_reason = "Insufficient Battery Capacity"

                    wing_material_cost = wing_mass * CARBON_FIBER_COST_PER_KG
                    total_aircraft_project_cost = pack_cost + wing_material_cost

                    if invalid_reason:
                        cruise_time_min = 0.0
                        utility_score = -99.00
                    else:
                        cruise_time_min = (available_cruise_energy / cruise_power_kw) * 60.0
                    
                        
                        time_score = 1.0 - ((cruise_time_min - TARGET_FLIGHT_TIME) / SCALE_DENOMINATOR)**2
                        cost_penalty = total_aircraft_project_cost / COST_DENOMINATOR
                        weight_penalty = current_mtow / WEIGHT_DENOMINATOR
                        
                        utility_score = (TIME_WEIGHTING_FACTOR * time_score) - (COST_WEIGHTING_FACTOR * cost_penalty) - (WEIGHT_WEIGHTING_FACTOR * weight_penalty)
                    
                    if i < Z_grid.shape[0] and j < Z_grid.shape[1]:
                        Z_grid[i, j] = utility_score + 5.0 
                    
                    # Print formatted table row based on status
                    if invalid_reason:
                        print(f"{N_p:<4} | {battery_mass:<9.1f} | {wing_mass:<9.1f} | {current_mtow:<7.1f} | {skin_thickness_m*1000:<9.2f} | {final_CL:<6.2f} | {cruise_time_min:<10.1f} | [REJECT: {invalid_reason}]")
                    else:
                        print(f"{N_p:<4} | {battery_mass:<9.1f} | {wing_mass:<9.1f} | {current_mtow:<7.1f} | {skin_thickness_m*1000:<9.2f} | {final_CL:<6.2f} | {cruise_time_min:<10.1f} | {utility_score:<8.2f}")                    
                    
                    station_max_stress = np.max(wing.bending_stress)

                    # Export to CSV anyway to record failure boundary vectors for Kriging models
                    with open(DATASET_PATH, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            root_chord, N_p, t_root, t_tip,
                            final_CL, CD_total, optimal_alpha_deg,
                            wing_mass, current_mtow, station_max_stress, utility_score
                        ])
                    
                    # Only allow globally valid designs to update the absolute optimum configuration
                    if not invalid_reason and utility_score > best_overall_utility:
                        best_overall_utility = utility_score
                        best_overall_Np = N_p
                        best_overall_chord = root_chord
                        best_overall_wing = wing
                        
                        best_overall_stats = {
                            "mtow": current_mtow, "time": cruise_time_min, 
                            "cost": total_aircraft_project_cost, "bat_mass": battery_mass,
                            "wing_mass": wing_mass, "skin_th": skin_thickness_m,
                            "area": wing_area_m2, "CL": final_CL, "CD": CD_total,
                            "alpha": optimal_alpha_deg,
                            "t_root": t_root,  # ADD THIS LINE
                            "t_tip": t_tip     # ADD THIS LINE
                        }

    # ==============================================================================
    # 7. METRIC VISIBILITY OUTPUT
    # ==============================================================================
    print("\n========================================================")
    print(f"GLOBAL OPTIMIZATION COMPLETE: BEST CONFIG FOUND!")
    print(f"Optimal Planform:  Root Chord = {best_overall_chord:.2f} m (Area = {best_overall_stats['area']:.2f} m^2)")
    print(f"Optimal Profiles:  Root t/c = {best_overall_stats['t_root']*100:.1f}% | Tip t/c = {best_overall_stats['t_tip']*100:.1f}%") # ADD THIS LINE
    print(f"Aerodynamics:      Cruise C_L = {best_overall_stats['CL']:.2f} | C_D = {best_overall_stats['CD']:.4f}")
    print(f"Required Alpha:    {best_overall_stats['alpha']:.2f}° (for OpenVSP / CFD validation)")
    print(f"Optimal Battery:   SERIES_CELL_NS{best_overall_Np}P ({best_overall_stats['bat_mass']:.1f} kg)")
    print(f"Optimal Wing Mass: {best_overall_stats['wing_mass']:.1f} kg (Skin: {best_overall_stats['skin_th']*1000:.2f} mm)")
    print(f"Final MTOW:        {best_overall_stats['mtow']:.1f} kg")
    print(f"Cruise Time:       {best_overall_stats['time']:.1f} minutes")
    print(f"Project Cost:      ${best_overall_stats['cost']:.2f}")
    print(f"Peak Utility Score: {best_overall_utility:.2f}")
    print("========================================================\n")

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X_grid, Y_grid, Z_grid, cmap='viridis', edgecolor='none', alpha=0.85)
    min_z = np.nanmin(Z_grid) if not np.isnan(np.nanmin(Z_grid)) else 0.0
    ax.contour(X_grid, Y_grid, Z_grid, zdir='z', offset=min_z, cmap='viridis', linestyles="dashed")
    
    ax.scatter([best_overall_Np], [best_overall_chord], [best_overall_utility + 5.0], 
               color='gold', marker='*', s=400, edgecolor='black', linewidth=1.5, zorder=10,
               label=f'GLOBAL OPTIMUM ({best_overall_Np}P @ {best_overall_chord:.2f}m Chord)')
    
    ax.set_title(f"AeroTrem MDO design space\nChord Sweep vs. Battery P-Strings vs. Global Utility (Cruise: {CRUISE_SPEED_MS} m/s)")
    ax.set_xlabel("Number of Parallel Cells ($N_p$)")
    ax.set_ylabel("Root Chord length (m)")
    ax.set_zlabel("Utility Map Score")
    ax.view_init(elev=28, azim=-128)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="Utility Map Score")
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.show()

    if best_overall_wing is not None:
        title = f"OPTIMAL GLOBAL CONFIGURATION: 96S{best_overall_Np}P\nRoot Chord: {best_overall_chord}m (Area: {best_overall_stats['area']:.1f}m2, Washout: {WASHOUT_ANGLE_DEG}deg)"
        
        # === REGENERATING ACCURATE GEOMETRY TEMPLATES FOR THE OPTIMAL DESIGN ===
        opt_root_code = f"251{int(best_overall_stats['t_root']*100):02d}"
        opt_tip_code = f"251{int(best_overall_stats['t_tip']*100):02d}"
        
        root_coords_template = generate_naca_5digit_coords(opt_root_code, num_points=120)
        tip_coords_template = generate_naca_5digit_coords(opt_tip_code, num_points=120)
        # =======================================================================
        
        interactive_stress_viewer(best_overall_wing, root_coords_template, tip_coords_template, best_overall_stats['skin_th'], config_title=title)