import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi, Delaunay, voronoi_plot_2d, delaunay_plot_2d
from scipy.stats import ks_2samp
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class VoronoiRobustnessAnalyzer:
    """
    Analyze robustness of Voronoi diagrams and Delaunay triangulations
    to Gaussian perturbations in point positions.
    """
    
    def __init__(self, seed=42):
        np.random.seed(seed)
    
    def generate_point_sets(self, n_points=50, domain_size=10):
        """Generate 5 different types of point distributions."""
        distributions = {}
        
        # 1. Regular grid
        grid_size = int(np.sqrt(n_points))
        x = np.linspace(1, domain_size-1, grid_size)
        y = np.linspace(1, domain_size-1, grid_size)
        X, Y = np.meshgrid(x, y)
        distributions['regular_grid'] = np.column_stack([X.ravel()[:n_points], Y.ravel()[:n_points]])
        
        # 2. Poisson random
        distributions['poisson_random'] = np.random.uniform(0, domain_size, (n_points, 2))
        
        # 3. Clustered (3 clusters)
        cluster_centers = np.array([[2, 2], [8, 8], [2, 8]])
        clustered = []
        points_per_cluster = n_points // 3
        for center in cluster_centers:
            cluster_points = np.random.normal(center, 0.8, (points_per_cluster, 2))
            clustered.append(cluster_points)
        # Add remaining points randomly
        remaining = n_points - 3 * points_per_cluster
        if remaining > 0:
            clustered.append(np.random.uniform(0, domain_size, (remaining, 2)))
        distributions['clustered'] = np.vstack(clustered)
        
        # 4. Perturbed grid (regular grid + small noise)
        perturbed_grid = distributions['regular_grid'].copy()
        perturbed_grid += np.random.normal(0, 0.2, perturbed_grid.shape)
        distributions['perturbed_grid'] = perturbed_grid
        
        # 5. Coastline/boundary (elongated distribution)
        t = np.linspace(0, 4*np.pi, n_points)
        coastline_x = 5 + 3 * np.cos(t) + np.random.normal(0, 0.3, n_points)
        coastline_y = 5 + 1.5 * np.sin(2*t) + np.random.normal(0, 0.2, n_points)
        distributions['coastline'] = np.column_stack([coastline_x, coastline_y])
        
        return distributions
    
    def create_degenerate_examples(self):
        """Create two examples with near-degenerate configurations."""
        examples = {}
        
        # Example 1: Near-cocircular points (4 points almost on a circle)
        center = np.array([5, 5])
        radius = 2.0
        angles = np.array([0, np.pi/2, np.pi, 3*np.pi/2])
        cocircular = center + radius * np.column_stack([np.cos(angles), np.sin(angles)])
        # Add tiny perturbation to make them "almost" cocircular
        cocircular += np.random.normal(0, 0.01, cocircular.shape)
        
        # Add some random points around
        extra_points = np.random.uniform(0, 10, (16, 2))
        examples['near_cocircular'] = np.vstack([cocircular, extra_points])
        
        # Example 2: Near-collinear points (multiple points almost on a line)
        line_points = np.linspace(1, 9, 6)
        collinear = np.column_stack([line_points, 5 + 0.01 * np.random.randn(6)])
        
        # Add points forming thin triangles
        thin_triangle_points = np.array([[2, 4.95], [4, 5.05], [6, 4.98], [8, 5.02]])
        extra_points = np.random.uniform(0, 10, (10, 2))
        examples['near_collinear'] = np.vstack([collinear, thin_triangle_points, extra_points])
        
        return examples
    
    def perturb_points(self, points, fraction_perturbed=0.3, perturbation_std=0.1):
        """Apply Gaussian perturbations to a fraction of points."""
        perturbed = points.copy()
        n_points = len(points)
        n_perturbed = int(fraction_perturbed * n_points)
        
        # Randomly select points to perturb
        indices = np.random.choice(n_points, n_perturbed, replace=False)
        
        # Apply Gaussian noise
        noise = np.random.normal(0, perturbation_std, (n_perturbed, 2))
        perturbed[indices] += noise
        
        return perturbed, indices
    
    def compute_voronoi_areas(self, vor):
        """Compute finite Voronoi cell areas."""
        areas = []
        for i, region in enumerate(vor.regions):
            if not region or -1 in region:  # Skip infinite regions
                continue
            polygon = vor.vertices[region]
            # Shoelace formula for polygon area
            area = 0.5 * abs(sum(polygon[i,0] * polygon[(i+1)%len(polygon),1] - 
                               polygon[(i+1)%len(polygon),0] * polygon[i,1] 
                               for i in range(len(polygon))))
            areas.append(area)
        return np.array(areas)
    
    def analyze_topology_changes(self, tri1, tri2):
        """Analyze topological changes between two Delaunay triangulations."""
        # Convert triangles to sets of edges
        def triangles_to_edges(triangles):
            edges = set()
            for tri in triangles:
                for i in range(3):
                    edge = tuple(sorted([tri[i], tri[(i+1)%3]]))
                    edges.add(edge)
            return edges
        
        edges1 = triangles_to_edges(tri1.simplices)
        edges2 = triangles_to_edges(tri2.simplices)
        
        # Count changes
        edges_lost = edges1 - edges2
        edges_gained = edges2 - edges1
        edges_preserved = edges1 & edges2
        
        return {
            'edges_lost': len(edges_lost),
            'edges_gained': len(edges_gained),
            'edges_preserved': len(edges_preserved),
            'total_edge_changes': len(edges_lost) + len(edges_gained),
            'change_fraction': (len(edges_lost) + len(edges_gained)) / len(edges1 | edges2)
        }
    
    def analyze_neighbor_changes(self, tri1, tri2):
        """Analyze how point neighborhoods change."""
        def get_neighbors(triangulation):
            neighbors = defaultdict(set)
            for triangle in triangulation.simplices:
                for i in range(3):
                    for j in range(3):
                        if i != j:
                            neighbors[triangle[i]].add(triangle[j])
            return neighbors
        
        neighbors1 = get_neighbors(tri1)
        neighbors2 = get_neighbors(tri2)
        
        neighbor_changes = []
        for point_id in neighbors1.keys():
            if point_id in neighbors2:
                old_neighbors = neighbors1[point_id]
                new_neighbors = neighbors2[point_id]
                
                lost = old_neighbors - new_neighbors
                gained = new_neighbors - old_neighbors
                
                change_fraction = (len(lost) + len(gained)) / max(len(old_neighbors | new_neighbors), 1)
                neighbor_changes.append(change_fraction)
        
        return np.array(neighbor_changes)
    
    def plot_comparison(self, original_points, perturbed_points, perturbed_indices, 
                       title_prefix="", figsize=(15, 10)):
        """Create comprehensive comparison plots."""
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle(f'{title_prefix} - Robustness Analysis', fontsize=14, fontweight='bold')
        
        # Original Voronoi
        vor_orig = Voronoi(original_points)
        voronoi_plot_2d(vor_orig, ax=axes[0,0], show_vertices=False, line_colors='blue', 
                        line_width=1, point_size=6)
        axes[0,0].set_title('Original Voronoi')
        axes[0,0].set_xlim(-1, 11)
        axes[0,0].set_ylim(-1, 11)
        
        # Perturbed Voronoi
        vor_pert = Voronoi(perturbed_points)
        voronoi_plot_2d(vor_pert, ax=axes[0,1], show_vertices=False, line_colors='red', 
                        line_width=1, point_size=6)
        # Highlight perturbed points
        axes[0,1].scatter(perturbed_points[perturbed_indices, 0], 
                         perturbed_points[perturbed_indices, 1], 
                         c='orange', s=50, zorder=5, label='Perturbed')
        axes[0,1].set_title('Perturbed Voronoi')
        axes[0,1].set_xlim(-1, 11)
        axes[0,1].set_ylim(-1, 11)
        axes[0,1].legend()
        
        # Overlay comparison
        voronoi_plot_2d(vor_orig, ax=axes[0,2], show_vertices=False, line_colors='blue', 
                        line_width=1, point_size=4, alpha=0.6)
        voronoi_plot_2d(vor_pert, ax=axes[0,2], show_vertices=False, line_colors='red', 
                        line_width=1, point_size=4, alpha=0.6)
        axes[0,2].set_title('Overlay (Blue=Orig, Red=Pert)')
        axes[0,2].set_xlim(-1, 11)
        axes[0,2].set_ylim(-1, 11)
        
        # Original Delaunay
        tri_orig = Delaunay(original_points)
        delaunay_plot_2d(tri_orig, ax=axes[1,0])
        axes[1,0].set_title('Original Delaunay')
        axes[1,0].set_xlim(-1, 11)
        axes[1,0].set_ylim(-1, 11)
        
        # Perturbed Delaunay
        tri_pert = Delaunay(perturbed_points)
        delaunay_plot_2d(tri_pert, ax=axes[1,1])
        axes[1,1].scatter(perturbed_points[perturbed_indices, 0], 
                         perturbed_points[perturbed_indices, 1], 
                         c='orange', s=50, zorder=5)
        axes[1,1].set_title('Perturbed Delaunay')
        axes[1,1].set_xlim(-1, 11)
        axes[1,1].set_ylim(-1, 11)
        
        # Metrics plot
        axes[1,2].axis('off')
        
        # Compute metrics
        areas_orig = self.compute_voronoi_areas(vor_orig)
        areas_pert = self.compute_voronoi_areas(vor_pert)
        
        # KS test for area distributions
        if len(areas_orig) > 0 and len(areas_pert) > 0:
            ks_stat, ks_p = ks_2samp(areas_orig, areas_pert)
        else:
            ks_stat, ks_p = np.nan, np.nan
        
        # Topology changes
        topo_changes = self.analyze_topology_changes(tri_orig, tri_pert)
        neighbor_changes = self.analyze_neighbor_changes(tri_orig, tri_pert)
        
        # Display metrics
        metrics_text = f"""
ROBUSTNESS METRICS

Topological Changes:
• Edges lost: {topo_changes['edges_lost']}
• Edges gained: {topo_changes['edges_gained']}
• Total edge changes: {topo_changes['total_edge_changes']}
• Change fraction: {topo_changes['change_fraction']:.3f}

Area Distribution:
• KS statistic: {ks_stat:.4f}
• KS p-value: {ks_p:.4f}

Neighbor Changes:
• Mean NN change: {np.mean(neighbor_changes):.3f}
• Max NN change: {np.max(neighbor_changes):.3f}
• Points affected: {np.sum(neighbor_changes > 0)}/{len(neighbor_changes)}

Perturbation:
• Points perturbed: {len(perturbed_indices)}
• Std deviation: varies by test
        """
        
        axes[1,2].text(0.05, 0.95, metrics_text, transform=axes[1,2].transAxes,
                      fontsize=10, verticalalignment='top', fontfamily='monospace',
                      bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        plt.show()
        
        return {
            'ks_stat': ks_stat,
            'ks_p': ks_p,
            'topology': topo_changes,
            'neighbor_changes': neighbor_changes
        }
    
    def run_robustness_analysis(self):
        """Run complete robustness analysis on all point types."""
        print("="*80)
        print("VORONOI/DELAUNAY ROBUSTNESS ANALYSIS")
        print("="*80)
        
        # Generate all point distributions
        distributions = self.generate_point_sets(n_points=50)
        degenerate_examples = self.create_degenerate_examples()
        
        # Combine all test cases
        all_cases = {**distributions, **degenerate_examples}
        
        results = {}
        
        # Test each distribution
        for name, points in all_cases.items():
            print(f"\nTesting: {name.upper()}")
            print("-" * 40)
            
            # Apply perturbation
            fraction_perturbed = 0.3
            perturbation_std = 0.15 if 'degenerate' not in name else 0.05  # Smaller for degenerate cases
            
            perturbed_points, perturbed_indices = self.perturb_points(
                points, fraction_perturbed, perturbation_std
            )
            
            # Analyze and plot
            metrics = self.plot_comparison(points, perturbed_points, perturbed_indices, 
                                         title_prefix=name.replace('_', ' ').title())
            
            results[name] = metrics
            
            # Print summary
            print(f"Topological change fraction: {metrics['topology']['change_fraction']:.3f}")
            print(f"KS test p-value: {metrics['ks_p']:.4f}")
            print(f"Mean neighbor change: {np.mean(metrics['neighbor_changes']):.3f}")
            
        return results

def main():
    """Run the complete robustness analysis."""
    analyzer = VoronoiRobustnessAnalyzer(seed=42)
    results = analyzer.run_robustness_analysis()
    
    # Summary comparison
    print("\n" + "="*80)
    print("SUMMARY COMPARISON")
    print("="*80)
    print(f"{'Distribution':<20} {'Topo Change':<12} {'KS p-value':<12} {'Mean NN Change':<15}")
    print("-" * 80)
    
    for name, metrics in results.items():
        topo_change = metrics['topology']['change_fraction']
        ks_p = metrics['ks_p']
        mean_nn_change = np.mean(metrics['neighbor_changes'])
        
        print(f"{name:<20} {topo_change:<12.3f} {ks_p:<12.4f} {mean_nn_change:<15.3f}")
    
    print("\nKey Insights:")
    print("• Lower KS p-values indicate more significant area distribution changes")
    print("• Higher topology change fractions indicate less robust structures")
    print("• Degenerate cases should show dramatic sensitivity to small perturbations")

if __name__ == "__main__":
    main()
