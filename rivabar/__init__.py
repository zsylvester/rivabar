"""
rivabar - A Python package to automatically extract channel centerlines and banklines from water index images of rivers
"""

# Rivabar - River Analysis and Centerline Extraction Package

# Import main function (extract_centerline is a backward-compatible alias)
from .core import map_river_banks, main, extract_centerline, count_skeleton_nodes

# Import River class for object-oriented API
from .river import River, collect_river_stats

# Import utility functions
from .utils import (
    convert_to_uint8, normalized_difference, get_cmap, find_condition,
    count_vertices, remove_endpoints, find_numbers_between,
    resample_and_smooth, compute_s_distance, find_closest_negative_minimum,
    visualize_curvature_circles, correlate_curves, visualize_dtw_correlations,
    resample_channel_width_to_centerline, get_width_and_curvature,
    compute_migration_distances, analyze_river_pairs_filtered, analyze_segment_group,
    analyze_all_segment_groups,
    plot_dtw_correlation, detect_high_variance_segments,
    run_dtw_by_stable_segments, plot_dtw_segments, create_dataframe_from_results,
    classify_pairs
)

# Import geometry utilities
from .geometry_utils import (
    convert_to_utm, convert_geographic_proj_to_utm, closest_point_on_segment,
    closest_segment, angle_between, extract_coords, find_matching_indices,
    getExtrapolatedLine, extend_line, find_closest_point, find_longer_segment_coords,
    find_graph_edges_close_to_start_and_end_points, insert_node
)

# Import data I/O functions
from .data_io import (
    process_band, read_landsat_data, read_water_index, create_mndwi,
    save_shapefiles, crop_geotiff, read_and_plot_im,
    downsample_raster, save_planetscope_river_result, MinimalDataset,
    create_water_mask_from_mapping, create_water_mask_from_river,
    normalize_image, crop_image_to_aoi, prepare_image_stack,
    estimate_cloud_fraction, filter_cloudy_images
)

# Import polygon processing functions
from .polygon_processing import (
    smooth_polygon, smooth_line, vertex_density_tolerance, smooth_banklines,
    smooth_main_bankline,
    simplify_if_needed, create_channel_nw_polygon, straighten_channel,
    straighten_polygon, polygon_to_svg, plot_polygon, one_time_step, create_main_channel_banks
)

# Import graph processing functions
from .graph_processing import (
    remove_dead_ends, create_directed_multigraph, truncate_graph_by_polygon,
    set_width_weights, find_end_nodes, flip_coords_and_widths,
    find_distance_between_nodes_and_other_node, find_pixel_distance_between_nodes_and_other_node,
    extend_cline, traverse_multigraph, find_start_node, find_cyclic_edges, remove_cycles, check_edges_around_islands,
    flip_edge, orient_terminal_edges,
    group_edges_to_subpaths, find_matching_subpaths, splice_paths, find_subpath,
    find_tributary_branches
)

# Import analysis functions
from .analysis import (
    analyze_width_and_wavelength, compute_curvature, find_zero_crossings,
    get_bank_coords, compute_mndwi_small_dist, set_half_channel_widths,
    get_bank_coords_for_main_channel, get_channel_widths_along_path,
    get_all_channel_widths, get_channel_mouth_polygon, filter_outlier_paths,
    classify_confluences_and_splits
)
from .temporal_analysis import map_graphs_over_time, calculate_node_displacement_deviation, find_common_confluences, match_river_segments, filter_rivers_by_length, match_rivers_to_images

# Import temporal analysis functions
from .temporal_analysis import (
    calculate_iou, modified_iou, cluster_polygons, get_ch_and_bar_areas,
    create_and_plot_bars, create_geodataframe_from_bank_polygons,
    create_dataframe_from_bank_polygons, convert_to_landsat_crs,
    collect_river_endpoints, plot_deposition_erosion_with_dates
)

# Import visualization functions
from .visualization import (
    plot_im_and_lines, plot_graph_w_colors,
    plot_graph_mappings, plot_deviation_histogram,
    plot_river_segments, plot_centerline_comparison, plot_pair,
    interactive_scatter, plot_prediction_map,
    select_aoi_interactive, make_river_evolution_frames, assemble_movie
)

# Import additional I/O functions
from .data_io import (
    gdfs_from_D_primal, write_shapefiles_and_graphs, merge_and_plot_channel_polygons
)

# Import prediction functions
from .prediction import (
    depth_from_width, nominal_migration_rate, predicted_migration_rate,
    calibrate_Cf, calibrate_kl, calibrate_from_curvature,
    calibrate_pair, calibrate_segment, predict_forward,
    detect_cutoff_risk, track_parameter_stability,
    temporal_cross_validate,
    calibrate_local_kl, calibrate_pair_local, calibrate_segment_local,
    predict_forward_local
)

__version__ = "0.2.0"
__author__ = "Zoltan Sylvester"
__email__ = "zoltan.sylvester@beg.utexas.edu"

__all__ = [
    # Core functions
    'map_river_banks', 'main', 'extract_centerline', 'count_skeleton_nodes',
    
    # River class (object-oriented API)
    'River', 'collect_river_stats',
    
    # Utility functions
    'convert_to_uint8', 'normalized_difference', 'get_cmap', 'find_condition',
    'count_vertices', 'remove_endpoints', 'find_numbers_between',
    'resample_and_smooth', 'compute_s_distance', 'find_closest_negative_minimum',
    'visualize_curvature_circles', 'correlate_curves', 'visualize_dtw_correlations',
    'resample_channel_width_to_centerline', 'get_width_and_curvature',
    'compute_migration_distances', 'analyze_river_pairs_filtered', 'analyze_segment_group',
    'analyze_all_segment_groups', 'create_dataframe_from_results',
    'plot_dtw_correlation', 'detect_high_variance_segments', 'run_dtw_by_stable_segments', 'plot_dtw_segments',
    'classify_pairs',
    
    # Geometry utilities
    'convert_to_utm', 'convert_geographic_proj_to_utm', 'closest_point_on_segment',
    'closest_segment', 'angle_between', 'extract_coords', 'find_matching_indices',
    'getExtrapolatedLine', 'extend_line', 'find_closest_point', 'find_longer_segment_coords',
    'find_graph_edges_close_to_start_and_end_points', 'insert_node',
    
    # Data I/O functions
    'process_band', 'read_landsat_data', 'read_water_index', 'create_mndwi',
    'save_shapefiles', 'crop_geotiff', 'read_and_plot_im', 'gdfs_from_D_primal',
    'write_shapefiles_and_graphs', 'merge_and_plot_channel_polygons', 
    'downsample_raster', 'save_planetscope_river_result', 'MinimalDataset',
    'create_water_mask_from_mapping', 'create_water_mask_from_river',
    'normalize_image', 'crop_image_to_aoi', 'prepare_image_stack',
    'estimate_cloud_fraction', 'filter_cloudy_images',
    
    # Polygon processing
    'smooth_polygon', 'smooth_line', 'vertex_density_tolerance', 'smooth_banklines',
    'smooth_main_bankline',
    'simplify_if_needed', 'create_channel_nw_polygon', 'plot_polygon', 'straighten_channel',
    'straighten_polygon', 'polygon_to_svg', 'one_time_step', 'create_main_channel_banks',
    
    # Graph processing
    'remove_dead_ends', 'create_directed_multigraph', 'truncate_graph_by_polygon',
    'set_width_weights', 'find_end_nodes', 'flip_coords_and_widths',
    'find_distance_between_nodes_and_other_node', 'find_pixel_distance_between_nodes_and_other_node',
    'extend_cline', 'traverse_multigraph', 'find_start_node', 'find_cyclic_edges', 'remove_cycles', 'check_edges_around_islands',
    'flip_edge', 'orient_terminal_edges',
    'group_edges_to_subpaths', 'find_matching_subpaths', 'splice_paths', 'find_subpath',
    'find_tributary_branches',
    
    # Analysis functions
    'analyze_width_and_wavelength', 'compute_curvature', 'find_zero_crossings',
    'get_bank_coords', 'compute_mndwi_small_dist', 'set_half_channel_widths',
    'get_bank_coords_for_main_channel', 'get_channel_widths_along_path',
    'get_all_channel_widths', 'get_channel_mouth_polygon', 'filter_outlier_paths',
    'classify_confluences_and_splits',
    
    # Temporal analysis
    'find_common_confluences', 'match_river_segments', 'filter_rivers_by_length',
    'match_rivers_to_images',
    'calculate_iou', 'modified_iou', 'cluster_polygons', 'get_ch_and_bar_areas',
    'create_and_plot_bars', 'create_geodataframe_from_bank_polygons',
    'create_dataframe_from_bank_polygons', 'convert_to_landsat_crs',
    'collect_river_endpoints', 'plot_deposition_erosion_with_dates',
    
    # Visualization
    'plot_im_and_lines', 'plot_graph_w_colors',
    'map_graphs_over_time', 'calculate_node_displacement_deviation',
    'select_aoi_interactive', 'make_river_evolution_frames', 'assemble_movie',
    'plot_graph_mappings', 'plot_deviation_histogram',
    'plot_river_segments', 'plot_centerline_comparison', 'plot_pair',
    'interactive_scatter',
    'plot_prediction_map',

    # Prediction
    'depth_from_width', 'nominal_migration_rate', 'predicted_migration_rate',
    'calibrate_Cf', 'calibrate_kl', 'calibrate_from_curvature',
    'calibrate_pair', 'calibrate_segment', 'predict_forward',
    'detect_cutoff_risk', 'track_parameter_stability',
    'temporal_cross_validate',
    'calibrate_local_kl', 'calibrate_pair_local', 'calibrate_segment_local',
    'predict_forward_local',
]