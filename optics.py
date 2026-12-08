import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from optiland import optic, analysis, optimization
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)

# ── Global constants ────────────────────────────────────────────────────
WAVELENGTHS_UM = [0.450, 0.532, 0.650]       # Blue, Green, Red
WAVELENGTH_NAMES = ['450 nm', '532 nm', '650 nm']
WAVELENGTH_COLORS = ['#3266ad', '#1D9E75', '#D85A30']
DETECTOR_ANGLES = [30, 60, 90]
BEAM_DIAMETER_MM = 3.0

OUTPUT_DIR = r'D:\\Documents\\My_documents\\MajorProject\\LaserAersolPM\\outputs'


# ======================================================================
#  PART 1: LASER COLLIMATOR DESIGN
# ======================================================================

def build_collimator_singlet():
    """
    Design a plano-convex singlet collimator lens.
    Converts diverging laser light into a collimated beam.
    
    Configuration:
        Object at infinity (collimated input, reversed for analysis)
        Plano-convex N-BK7, f ≈ 10 mm
        EPD = 3 mm (beam diameter)
    """
    lens = optic.Optic()
    
    # Object at infinity (collimated source for reverse analysis)
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    
    # Plano-convex lens (curved side first)
    lens.surfaces.add(index=1, radius=10.3, thickness=2.5,
                      is_stop=True, material='N-BK7')
    lens.surfaces.add(index=2, radius=np.inf, thickness=50.0)
    
    # Image plane (focus check at 50 mm distance)
    lens.surfaces.add(index=3)
    
    # System configuration
    lens.set_aperture(aperture_type='EPD', value=BEAM_DIAMETER_MM)
    lens.fields.set_type(field_type='angle')
    lens.fields.add(y=0)
    
    # Three laser wavelengths
    for i, wl in enumerate(WAVELENGTHS_UM):
        lens.wavelengths.add(value=wl, is_primary=(i == 1))
    
    return lens


def build_collimator_doublet():
    """
    Design an achromatic doublet collimator.
    N-BK7 (crown) + SF2 (flint) cemented doublet.
    Corrects chromatic aberration across 450-650 nm.
    """
    lens = optic.Optic()
    
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    
    # Crown element (N-BK7): positive power
    lens.surfaces.add(index=1, radius=12.0, thickness=3.0,
                      is_stop=True, material='N-BK7')
    # Cemented interface
    lens.surfaces.add(index=2, radius=-8.5, thickness=1.5,
                      material='SF2')
    # Flint rear surface
    lens.surfaces.add(index=3, radius=-25.0, thickness=50.0)
    
    # Image plane
    lens.surfaces.add(index=4)
    
    lens.set_aperture(aperture_type='EPD', value=BEAM_DIAMETER_MM)
    lens.fields.set_type(field_type='angle')
    lens.fields.add(y=0)
    
    for i, wl in enumerate(WAVELENGTHS_UM):
        lens.wavelengths.add(value=wl, is_primary=(i == 1))
    
    return lens


# ======================================================================
#  PART 2: DETECTOR COLLECTION OPTICS
# ======================================================================

def build_collection_lens(angle_deg):
    """
    Design a collection lens for a detector at a given scattering angle.
    Focuses scattered light from the scattering volume onto a photodiode.
    
    Parameters
    ----------
    angle_deg : int
        Detector angle (30, 60, or 90 degrees).
    """
    lens = optic.Optic()
    
    # Object: scattering volume (treated as distant point source)
    lens.surfaces.add(index=0, radius=np.inf, thickness=15.0)
    
    # Collection lens: biconvex N-BK7
    # Adjust radii based on angle (optimize later)
    if angle_deg == 30:
        r1, r2 = 8.0, -12.0
    elif angle_deg == 60:
        r1, r2 = 7.5, -10.0
    else:  # 90°
        r1, r2 = 7.0, -9.0
    
    lens.surfaces.add(index=1, radius=r1, thickness=3.0,
                      is_stop=True, material='N-BK7')
    lens.surfaces.add(index=2, radius=r2, thickness=5.0)
    
    # Photodiode active area (image plane)
    lens.surfaces.add(index=3)
    
    lens.set_aperture(aperture_type='EPD', value=BEAM_DIAMETER_MM)
    lens.fields.set_type(field_type='angle')
    lens.fields.add(y=0)
    
    for i, wl in enumerate(WAVELENGTHS_UM):
        lens.wavelengths.add(value=wl, is_primary=(i == 1))
    
    return lens


# ======================================================================
#  PART 3: OPTIMIZATION
# ======================================================================

def optimize_collimator(lens, label='Collimator'):
    """Optimize lens radii to minimize RMS spot size."""
    problem = optimization.OptimizationProblem()
    
    # Operand: minimize RMS spot size
    problem.add_operand(
        operand_type='rms_spot_size',
        target=0, weight=1,
        input_data={
            'optic': lens,
            'surface_number': len(lens.surfaces.surfaces) - 1,
            'Hx': 0, 'Hy': 0,
            'num_rays': 32,
            'wavelength': 0.532,
            'distribution': 'uniform',
        }
    )
    
    # Variables: radii of curvature
    for surf_idx in range(1, len(lens.surfaces.surfaces) - 1):
        problem.add_variable(
            lens, 'radius',
            surface_number=surf_idx,
            min_val=-200, max_val=200,
        )
    
    # Run optimization
    opt = optimization.LeastSquares(problem)
    opt.optimize()
    
    print(f'\n{label} optimization complete.')
    problem.info()
    return lens


# ======================================================================
#  PART 4: ANALYSIS AND VISUALIZATION
# ======================================================================

def analyze_system(lens, title, filename_prefix):
    """Generate complete analysis suite for an optical system."""
    
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(f'Mini-LIDAR Optical Analysis: {title}',
                 fontsize=15, fontweight='500')
    
    # ── 1a: Lens layout ─────────────────────────────────────────────
    ax1 = fig.add_subplot(2, 2, 1)
    lens.draw(ax=ax1)
    ax1.set_title('Optical layout', fontsize=12, fontweight='500')
    
    # ── 1b: Spot diagram (separate fig, then embed) ────────────────
    ax2 = fig.add_subplot(2, 2, 2)
    try:
        spot = analysis.SpotDiagram(lens)
        spot_fig, spot_axes = spot.view()
        
        # Copy spot data from the generated figure
        for src_ax in spot_fig.get_axes():
            for line in src_ax.get_lines():
                ax2.plot(line.get_xdata(), line.get_ydata(),
                        marker='.', linestyle='none', markersize=1,
                        color=line.get_color(), alpha=0.5)
            for coll in src_ax.collections:
                try:
                    offsets = coll.get_offsets()
                    if len(offsets) > 0:
                        ax2.scatter(offsets[:, 0], offsets[:, 1], s=0.5,
                                   alpha=0.5)
                except Exception:
                    pass
            ax2.set_xlabel(src_ax.get_xlabel())
            ax2.set_ylabel(src_ax.get_ylabel())
        plt.close(spot_fig)
    except Exception as e:
        ax2.text(0.5, 0.5, f'Spot diagram\n{str(e)[:60]}',
                transform=ax2.transAxes, ha='center', fontsize=9)
    ax2.set_title('Spot diagram', fontsize=12, fontweight='500')
    ax2.set_aspect('equal')
    
    # ── 1c: Ray fan ────────────────────────────────────────────────
    ax3 = fig.add_subplot(2, 2, 3)
    try:
        fan = analysis.RayFan(lens)
        fan_fig, fan_axes = fan.view()
        for src_ax in fan_fig.get_axes():
            for line in src_ax.get_lines():
                ax3.plot(line.get_xdata(), line.get_ydata(),
                        color=line.get_color(), linewidth=1)
            ax3.set_xlabel(src_ax.get_xlabel())
            ax3.set_ylabel(src_ax.get_ylabel())
            break  # take first subplot only
        plt.close(fan_fig)
    except Exception as e:
        ax3.text(0.5, 0.5, f'Ray fan\n{str(e)[:60]}',
                transform=ax3.transAxes, ha='center', fontsize=9)
    ax3.set_title('Ray fan (transverse aberration)',
                  fontsize=12, fontweight='500')
    ax3.grid(True, alpha=0.2)
    
    # ── 1d: System info text ───────────────────────────────────────
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    try:
        lens.updater.update_paraxial()
        efl = lens.paraxial.f2()
        fno = lens.paraxial.FNO()
    except Exception:
        efl, fno = float('nan'), float('nan')
    
    wl_str = ', '.join([f'{int(wl*1000)} nm' for wl in WAVELENGTHS_UM])
    info_text = (
        f'System: {title}\n\n'
        f'Effective focal length: {efl:.2f} mm\n'
        f'F-number: {fno:.2f}\n'
        f'Entrance pupil: {BEAM_DIAMETER_MM} mm\n'
        f'Wavelengths: {wl_str}\n'
        f'Surfaces: {len(lens.surfaces.surfaces)}\n\n'
        f'Framework: Optiland (Python)\n'
        f'Open-source alternative to Zemax'
    )
    ax4.text(0.1, 0.9, info_text, transform=ax4.transAxes,
            fontsize=12, verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))
    ax4.set_title('System parameters', fontsize=12, fontweight='500')
    
    plt.tight_layout()
    filepath = f'{OUTPUT_DIR}/{filename_prefix}_analysis.png'
    fig.savefig(filepath, dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f'  Saved: {filepath}')
    return filepath


def chromatic_analysis(lens, title, filename_prefix):
    """
    Analyze chromatic performance across 450-650 nm.
    Generates through-focus spot diagrams at each wavelength.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Mini-LIDAR Chromatic Analysis: {title}',
                 fontsize=14, fontweight='500')
    
    for i, (wl, name, color) in enumerate(
            zip(WAVELENGTHS_UM, WAVELENGTH_NAMES, WAVELENGTH_COLORS)):
        
        # Build single-wavelength version for analysis
        mono = optic.Optic()
        for s in lens.surfaces.surfaces:
            kwargs = {
                'index': s.index,
                'radius': s.radius,
                'thickness': s.geometry.cs.z if hasattr(s.geometry, 'cs') else 0,
            }
            if hasattr(s, 'material_post') and s.material_post is not None:
                mat_name = getattr(s.material_post, 'name', None)
                if mat_name and mat_name != 'air':
                    kwargs['material'] = mat_name
            if s.is_stop:
                kwargs['is_stop'] = True
            mono.surfaces.add(**kwargs)
        
        mono.set_aperture(aperture_type='EPD', value=BEAM_DIAMETER_MM)
        mono.fields.set_type(field_type='angle')
        mono.fields.add(y=0)
        mono.wavelengths.add(value=wl, is_primary=True)
        
        try:
            spot = analysis.SpotDiagram(mono)
            spot.view(ax=axes[i])
        except Exception:
            axes[i].text(0.5, 0.5, f'Spot at {name}',
                        transform=axes[i].transAxes, ha='center')
        
        axes[i].set_title(f'λ = {name}', fontsize=12,
                         fontweight='500', color=color)
    
    filepath = f'{OUTPUT_DIR}/{filename_prefix}_chromatic.png'
    fig.savefig(filepath, dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f'  Saved: {filepath}')
    return filepath


def compute_paraxial_report(lens, title):
    """Print paraxial properties."""
    lens.updater.update_paraxial()
    
    print(f'\n{"="*60}')
    print(f'  PARAXIAL REPORT: {title}')
    print(f'{"="*60}')
    try:
        efl = lens.paraxial.f2()
        fno = lens.paraxial.FNO()
    except Exception:
        efl, fno = float('nan'), float('nan')
    print(f'  Effective focal length (EFL) : {efl:.3f} mm')
    print(f'  F-number                     : {fno:.2f}')
    print(f'  Entrance pupil diameter      : {BEAM_DIAMETER_MM:.1f} mm')
    print(f'  Number of surfaces           : {len(lens.surfaces.surfaces)}')
    print(f'{"="*60}\n')


# ======================================================================
#  PART 5: COMPREHENSIVE MULTI-SYSTEM COMPARISON
# ======================================================================

def comparative_summary(systems, labels, filename):
    """
    Generate a combined figure comparing all optical subsystems.
    """
    n = len(systems)
    fig, axes = plt.subplots(2, n, figsize=(6*n, 10))
    
    if n == 1:
        axes = axes.reshape(2, 1)
    
    fig.suptitle('Mini-LIDAR Optical Subsystems — Comparative Overview',
                 fontsize=15, fontweight='500')
    
    for i, (lens, label) in enumerate(zip(systems, labels)):
        # Top row: layout
        lens.draw(ax=axes[0, i])
        axes[0, i].set_title(f'{label}\nOptical layout', fontsize=11,
                            fontweight='500')
        
        # Bottom row: spot diagram
        try:
            spot = analysis.SpotDiagram(lens)
            spot_fig, _ = spot.view()
            # Copy data from spot figure
            for src_ax in spot_fig.get_axes():
                for coll in src_ax.collections:
                    try:
                        offsets = coll.get_offsets()
                        if len(offsets) > 0:
                            axes[1, i].scatter(offsets[:, 0], offsets[:, 1],
                                              s=0.3, alpha=0.5)
                    except Exception:
                        pass
                for line in src_ax.get_lines():
                    axes[1, i].plot(line.get_xdata(), line.get_ydata(),
                                  '.', markersize=0.5, color=line.get_color())
                break
            plt.close(spot_fig)
            axes[1, i].set_aspect('equal')
            axes[1, i].set_title(f'{label}\nSpot diagram', fontsize=11,
                                fontweight='500')
        except Exception as e:
            axes[1, i].text(0.5, 0.5, f'Spot N/A\n{e}',
                           transform=axes[1, i].transAxes, ha='center',
                           fontsize=9)
            axes[1, i].set_title(f'{label}\nSpot diagram', fontsize=11)
    
    plt.tight_layout()
    filepath = f'{OUTPUT_DIR}/{filename}'
    fig.savefig(filepath, dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f'  Saved: {filepath}')
    return filepath


# ======================================================================
#  PART 6: SCATTERING GEOMETRY VISUALIZATION
# ======================================================================

def plot_lidar_geometry():
    """
    Visualize the Mini-LIDAR scattering geometry:
    laser beam, scattering volume, three detectors at 30/60/90°.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Laser beam (horizontal)
    ax.annotate('', xy=(8, 0), xytext=(-3, 0),
                arrowprops=dict(arrowstyle='->', color='#1D9E75',
                               lw=2.5))
    ax.text(-3.5, 0.3, 'Laser beam\n(450/532/650 nm)',
            fontsize=10, color='#1D9E75', fontweight='500')
    
    # Scattering volume (center circle)
    circle = plt.Circle((0, 0), 0.5, color='#E8593C', alpha=0.3,
                        label='Scattering volume')
    ax.add_patch(circle)
    ax.plot(0, 0, 'o', color='#E8593C', markersize=8)
    ax.text(0.7, -0.7, 'Scattering\nvolume', fontsize=9,
            color='#E8593C', ha='left')
    
    # Detectors at 30°, 60°, 90°
    for angle, color, label in [
        (30, '#3266ad', 'Detector 1 (30°)\nForward scatter'),
        (60, '#7F77DD', 'Detector 2 (60°)\nSide scatter'),
        (90, '#D85A30', 'Detector 3 (90°)\nBackscatter'),
    ]:
        rad = np.deg2rad(angle)
        x = 6 * np.cos(rad)
        y = 6 * np.sin(rad)
        
        # Scattered light path
        ax.annotate('', xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', color=color,
                                   lw=1.5, ls='--'))
        
        # Detector box
        rect = plt.Rectangle((x-0.8, y-0.4), 1.6, 0.8,
                             facecolor=color, alpha=0.2,
                             edgecolor=color, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x, y, f'{angle}°', ha='center', va='center',
               fontsize=10, fontweight='500', color=color)
        ax.text(x, y+1.2, label, ha='center', va='bottom',
               fontsize=9, color=color)
        
        # Angle arc
        theta = np.linspace(0, np.deg2rad(angle), 50)
        r_arc = 2.5
        ax.plot(r_arc*np.cos(theta), r_arc*np.sin(theta),
               '-', color=color, alpha=0.4, lw=1)
    
    ax.set_xlim(-5, 9)
    ax.set_ylim(-2, 9)
    ax.set_aspect('equal')
    ax.set_xlabel('Z [mm]', fontsize=11)
    ax.set_ylabel('Y [mm]', fontsize=11)
    ax.set_title('Mini-LIDAR Scattering Geometry\n'
                 '3 wavelengths × 3 detector angles = 9-channel measurement',
                 fontsize=13, fontweight='500')
    ax.grid(True, alpha=0.15)
    ax.legend(loc='upper left', fontsize=9)
    
    filepath = f'{OUTPUT_DIR}/lidar_geometry.png'
    fig.savefig(filepath, dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f'  Saved: {filepath}')
    return filepath


# ======================================================================
#  PART 7: CHROMATIC FOCAL SHIFT PLOT
# ======================================================================

def chromatic_focal_shift(lens, title, filename_prefix):
    """
    Compute chromatic focal shift using the lensmaker's equation
    and Sellmeier dispersion for N-BK7.
    """
    # N-BK7 Sellmeier coefficients
    B1, B2, B3 = 1.03961212, 0.231792344, 1.01046945
    C1, C2, C3 = 0.00600069867, 0.0200179144, 103.560653
    
    def nbk7_index(wl_um):
        w2 = wl_um**2
        n2 = 1 + B1*w2/(w2-C1) + B2*w2/(w2-C2) + B3*w2/(w2-C3)
        return np.sqrt(n2)
    
    # SF2 Sellmeier coefficients
    SB1, SB2, SB3 = 1.40301821, 0.231767504, 0.939056586
    SC1, SC2, SC3 = 0.0105795466, 0.0493226978, 112.405955
    
    def sf2_index(wl_um):
        w2 = wl_um**2
        n2 = 1 + SB1*w2/(w2-SC1) + SB2*w2/(w2-SC2) + SB3*w2/(w2-SC3)
        return np.sqrt(n2)
    
    # Get lens surface radii
    surfaces = lens.surfaces.surfaces
    radii = []
    for s in surfaces:
        r = s.geometry.radius if hasattr(s.geometry, 'radius') else np.inf
        if r is not None and abs(r) < 1e10:
            radii.append(r)
    
    wavelengths = np.linspace(0.430, 0.670, 50)
    focal_lengths = []
    
    n_surfaces = len(surfaces)
    is_doublet = n_surfaces >= 5
    
    for wl in wavelengths:
        n_bk7 = nbk7_index(wl)
        
        if is_doublet and len(radii) >= 3:
            # Doublet: two thin lenses cemented
            n_sf2 = sf2_index(wl)
            R1, R2, R3 = radii[0], radii[1], radii[2]
            phi1 = (n_bk7 - 1) * (1/R1 - 1/R2)  # crown power
            phi2 = (n_sf2 - 1) * (1/R2 - 1/R3)  # flint power
            phi_total = phi1 + phi2
        elif len(radii) >= 2:
            # Singlet
            R1, R2 = radii[0], radii[1]
            phi_total = (n_bk7 - 1) * (1/R1 - 1/R2)
        else:
            focal_lengths.append(np.nan)
            continue
        
        if abs(phi_total) > 1e-10:
            focal_lengths.append(1.0 / phi_total)
        else:
            focal_lengths.append(np.nan)
    
    focal_lengths = np.array(focal_lengths)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    valid = ~np.isnan(focal_lengths)
    ax.plot(wavelengths[valid]*1000, focal_lengths[valid], 'k-', linewidth=2)
    
    for wl, name, color in zip(WAVELENGTHS_UM, WAVELENGTH_NAMES,
                                WAVELENGTH_COLORS):
        idx = np.argmin(np.abs(wavelengths - wl))
        if not np.isnan(focal_lengths[idx]):
            ax.axvline(wl*1000, color=color, ls='--', alpha=0.5, lw=1)
            ax.plot(wl*1000, focal_lengths[idx], 'o', color=color,
                   markersize=10, zorder=5)
            ax.annotate(f'{name}\nf = {focal_lengths[idx]:.2f} mm',
                       xy=(wl*1000, focal_lengths[idx]),
                       xytext=(wl*1000 + 15, focal_lengths[idx] +
                              0.02*(max(focal_lengths[valid])-min(focal_lengths[valid]))),
                       fontsize=9, color=color,
                       arrowprops=dict(arrowstyle='->', color=color))
    
    ax.set_xlabel('Wavelength [nm]', fontsize=12)
    ax.set_ylabel('Effective Focal Length [mm]', fontsize=12)
    ax.set_title(f'{title} — Chromatic Focal Shift (430–670 nm)',
                fontsize=13, fontweight='500')
    ax.grid(True, alpha=0.2)
    
    valid_fl = focal_lengths[valid]
    if len(valid_fl) > 0:
        shift = max(valid_fl) - min(valid_fl)
        ax.text(0.02, 0.95, f'Total focal shift: Δf = {shift:.3f} mm',
               transform=ax.transAxes, fontsize=11,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    filepath = f'{OUTPUT_DIR}/{filename_prefix}_chromatic_shift.png'
    fig.savefig(filepath, dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f'  Saved: {filepath}')
    return filepath


# ======================================================================
#  MAIN EXECUTION
# ======================================================================

def main():
    print('='*70)
    print('  MINI-LIDAR OPTICAL DESIGN SIMULATION')
    print('  Using Optiland (Open-Source Python Framework)')
    print('  NIT Hamirpur — B.Tech Engineering Physics — 2026')
    print('='*70)
    
    all_files = []
    
    # ── 1. Scattering geometry ──────────────────────────────────────
    print('\n[1/7] Generating scattering geometry diagram...')
    f = plot_lidar_geometry()
    all_files.append(f)
    
    # ── 2. Singlet collimator ───────────────────────────────────────
    print('\n[2/7] Designing singlet collimator...')
    singlet = build_collimator_singlet()
    compute_paraxial_report(singlet, 'Singlet Collimator (pre-optimization)')
    
    print('  Optimizing singlet collimator...')
    singlet = optimize_collimator(singlet, 'Singlet Collimator')
    compute_paraxial_report(singlet, 'Singlet Collimator (post-optimization)')
    
    f = analyze_system(singlet, 'Singlet Collimator', 'singlet_collimator')
    all_files.append(f)
    
    # ── 3. Achromatic doublet collimator ────────────────────────────
    print('\n[3/7] Designing achromatic doublet collimator...')
    doublet = build_collimator_doublet()
    compute_paraxial_report(doublet, 'Achromatic Doublet (pre-optimization)')
    
    print('  Optimizing achromatic doublet...')
    doublet = optimize_collimator(doublet, 'Achromatic Doublet')
    compute_paraxial_report(doublet, 'Achromatic Doublet (post-optimization)')
    
    f = analyze_system(doublet, 'Achromatic Doublet Collimator',
                       'doublet_collimator')
    all_files.append(f)
    
    # ── 4. Chromatic focal shift comparison ────────────────────────
    print('\n[4/7] Computing chromatic focal shift...')
    f = chromatic_focal_shift(singlet, 'Singlet Collimator',
                              'singlet')
    all_files.append(f)
    f = chromatic_focal_shift(doublet, 'Achromatic Doublet',
                              'doublet')
    all_files.append(f)
    
    # ── 5. Detector collection optics ──────────────────────────────
    print('\n[5/7] Designing detector collection optics...')
    collectors = []
    for angle in DETECTOR_ANGLES:
        print(f'  Building {angle}° collection lens...')
        coll = build_collection_lens(angle)
        compute_paraxial_report(coll, f'Collection Lens ({angle}°)')
        f = analyze_system(coll, f'Collection Lens ({angle}° Detector)',
                           f'collector_{angle}deg')
        all_files.append(f)
        collectors.append(coll)
    
    # ── 6. Comparative overview ────────────────────────────────────
    print('\n[6/7] Generating comparative overview...')
    all_systems = [singlet, doublet] + collectors
    all_labels = ['Singlet\nCollimator', 'Doublet\nCollimator',
                  'Collector\n30°', 'Collector\n60°', 'Collector\n90°']
    f = comparative_summary(all_systems, all_labels,
                           'comparative_overview.png')
    all_files.append(f)
    
    # ── 7. Summary table ───────────────────────────────────────────
    print('\n[7/7] Generating summary...')
    print('\n' + '='*70)
    print('  DESIGN SUMMARY')
    print('='*70)
    print(f'  {"System":<30s} {"EFL (mm)":>10s} {"F/#":>8s}')
    print(f'  {"-"*48}')
    
    for lens_sys, label in zip(all_systems, all_labels):
        try:
            lens_sys.updater.update_paraxial()
            efl = lens_sys.paraxial.f2()
            fno = lens_sys.paraxial.FNO()
            clean_label = label.replace('\n', ' ')
            print(f'  {clean_label:<30s} {efl:>10.3f} {fno:>8.2f}')
        except Exception:
            clean_label = label.replace('\n', ' ')
            print(f'  {clean_label:<30s} {"N/A":>10s} {"N/A":>8s}')
    
    print('='*70)
    print(f'\n  Total figures generated: {len(all_files)}')
    print(f'  Output directory: {OUTPUT_DIR}/')
    print('\n  Files:')
    for f in all_files:
        print(f'    → {f}')
    
    print('\n' + '='*70)
    print('  SIMULATION COMPLETE')
    print('='*70)
    
    return all_files


if __name__ == '__main__':
    output_files = main()