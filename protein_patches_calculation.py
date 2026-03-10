# MRC Voxel Weighted Grayscale Calculation (From CSV Coordinates/Normals)
# Functionality: Automatic CSV-MRC matching → Calculate 5×5×1 weighted grayscale values for 1-20 steps along positive normal direction → Export new CSV files + Summary of mean values
import numpy as np
import pandas as pd
import mrcfile
from tqdm.notebook import tqdm
import os
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

class CSVBasedWeightedAnalyzer:
    def __init__(self, mrc_dir, input_csv_dir, output_csv_dir, summary_csv_path):
        """
        Initialize the analyzer for weighted grayscale calculation
        
        Parameters:
            mrc_dir: Path to directory containing MRC files (with _region_normalized-1.mrc suffix)
            input_csv_dir: Path to directory containing input CSV files (with x/y/z, normal_x/y/z columns)
            output_csv_dir: Path to directory for saving output CSV files
            summary_csv_path: Path to CSV file for saving summarized mean values (junzhi.csv)
        """
        self.mrc_dir = mrc_dir
        self.input_csv_dir = input_csv_dir
        self.output_csv_dir = output_csv_dir
        self.summary_csv_path = summary_csv_path
        
        # Core parameters: 5×5×1 neighborhood in plane perpendicular to normal vector (±2 steps in plane)
        self.data_data = None  # MRC data corresponding to current CSV file
        self.data_shape = None # Dimensions of current MRC data
        self.sample_steps = np.arange(1, 21)  # Only 1-20 steps along positive normal direction
        self.plane_radius = 2  # ±2 steps in perpendicular plane (5×5 neighborhood)
        
        # Create output directory if not exists
        Path(self.output_csv_dir).mkdir(parents=True, exist_ok=True)
        # Storage for summarized mean values
        self.summary_data = []

    def _parse_csv_prefix(self, csv_filename):
        """Parse prefix (numeric part before first underscore) from CSV filename
        
        Example: 330_imm_pos-2.csv → extract 330; 123_abc.csv → extract 123
        """
        prefix = csv_filename.split('_')[0]
        # Validate if prefix is numeric
        if not prefix.isdigit():
            raise ValueError(f"Prefix of CSV file {csv_filename} is not numeric, cannot match MRC file")
        return prefix

    def _load_mrc_by_prefix(self, prefix):
        """Load corresponding MRC file based on numeric prefix"""
        # Construct MRC filename: {prefix}_region_normalized-1.mrc
        mrc_filename = f"{prefix}_region_normalized-1.mrc"
        mrc_path = os.path.join(self.mrc_dir, mrc_filename)
        
        # Check if MRC file exists
        if not os.path.exists(mrc_path):
            raise FileNotFoundError(f"Matching MRC file not found: {mrc_path}")
        
        # Load MRC data
        try:
            with mrcfile.open(mrc_path, mode='r') as mrc:
                self.data_data = mrc.data.copy()
                self.data_shape = self.data_data.shape
                print(f"Successfully loaded matching MRC file: {mrc_filename}")
                print(f"   MRC dimensions (z, y, x): {self.data_shape}")
                print(f"   Grayscale value range: {self.data_data.min():.6f} ~ {self.data_data.max():.6f}")
        except Exception as e:
            raise ValueError(f"Failed to load MRC file {mrc_filename}: {str(e)}")

    def _get_orthogonal_basis(self, normal):
        """Generate two orthogonal basis vectors for plane perpendicular to normal vector (Gram-Schmidt orthogonalization)"""
        # Handle zero vector (avoid calculation errors)
        if np.linalg.norm(normal) < 1e-6:
            return np.array([1,0,0]), np.array([0,1,0])
        
        # Normalize normal vector
        normal = normal / np.linalg.norm(normal)
        
        # Generate first non-parallel vector
        if abs(normal[0]) < abs(normal[1]):
            vec1 = np.array([1.0, 0.0, 0.0])
        else:
            vec1 = np.array([0.0, 1.0, 0.0])
        
        # Orthogonalize to get first basis vector u
        u = vec1 - np.dot(vec1, normal) * normal
        u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([0,1,0])
        
        # Cross product to get second basis vector v
        v = np.cross(normal, u)
        v = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-6 else np.array([0,0,1])
        
        return u, v

    def _get_plane_5x5x1_weighted_mean(self, center_point, normal):
        """Calculate weighted mean of 5×5×1 neighborhood in plane perpendicular to normal vector"""
        if self.data_data is None:
            return np.nan
        
        z_size, y_size, x_size = self.data_shape
        cx, cy, cz = center_point  # Sampling center point on normal vector
        
        # Generate orthogonal basis perpendicular to normal vector
        u, v = self._get_orthogonal_basis(normal)
        
        # Generate 5×5 points in plane
        plane_points = []
        layers = []
        for du in range(-self.plane_radius, self.plane_radius + 1):
            for dv in range(-self.plane_radius, self.plane_radius + 1):
                offset = du * u + dv * v
                px = int(round(cx + offset[0]))
                py = int(round(cy + offset[1]))
                pz = int(round(cz + offset[2]))
                
                # Coordinate validity check
                if 0 <= px < x_size and 0 <= py < y_size and 0 <= pz < z_size:
                    plane_points.append((px, py, pz))
                    layers.append(max(abs(du), abs(dv)))
        
        if len(plane_points) == 0:
            return np.nan
        
        # Calculate weighted mean
        total_weight = 0.0
        weighted_sum = 0.0
        for (px, py, pz), layer in zip(plane_points, layers):
            gray_val = self.data_data[pz, py, px]
            weight = 1.0 / (1.0 + layer)
            weighted_sum += gray_val * weight
            total_weight += weight
        
        return weighted_sum / total_weight if total_weight > 0 else np.nan

    def process_single_csv(self, csv_file):
        """Process single CSV file: match MRC → calculate weighted grayscale values for 1-20 steps"""
        csv_basename = os.path.basename(csv_file)
        print(f"=====================================")
        print(f"Starting processing file: {csv_basename}")
        
        try:
            # Step 1: Parse CSV prefix
            csv_prefix = self._parse_csv_prefix(csv_basename)
            print(f"Parsed CSV prefix: {csv_prefix}")
            
            # Step 2: Load matching MRC file
            self._load_mrc_by_prefix(csv_prefix)
            
            # Step 3: Read input CSV
            df = pd.read_csv(csv_file)
            
            # Validate required columns
            required_cols = ['x', 'y', 'z', 'normal_x', 'normal_y', 'normal_z']
            if not all(col in df.columns for col in required_cols):
                print(f"CSV file {csv_basename} missing required columns ({required_cols}), skipped")
                return
            
            # Initialize step columns
            step_cols = [f'step_{s}_weighted_gray' for s in self.sample_steps]
            for col in step_cols:
                df[col] = np.nan
            
            # Step 4: Iterate through each point to calculate step values
            valid_points = 0
            for idx in tqdm(range(len(df)), desc=f"Calculating step values for {csv_basename}"):
                # Get coordinates and normal vector
                x = df.loc[idx, 'x']
                y = df.loc[idx, 'y']
                z = df.loc[idx, 'z']
                normal = np.array([
                    df.loc[idx, 'normal_x'],
                    df.loc[idx, 'normal_y'],
                    df.loc[idx, 'normal_z']
                ])
                
                # Normalize normal vector
                norm_norm = np.linalg.norm(normal)
                if norm_norm < 1e-6:
                    continue  # Skip invalid normal vectors
                
                normal = normal / norm_norm
                valid_points += 1
                
                # Iterate through 1-20 steps (positive direction)
                for j, step in enumerate(self.sample_steps):
                    # Calculate sampling point on normal vector at this step
                    target_point = np.array([x, y, z]) + np.round(normal * step).astype(int)
                    tx, ty, tz = target_point
                    
                    # Calculate weighted mean if coordinates are valid
                    if (0 <= tx < self.data_shape[2] and 
                        0 <= ty < self.data_shape[1] and 
                        0 <= tz < self.data_shape[0]):
                        df.loc[idx, step_cols[j]] = self._get_plane_5x5x1_weighted_mean(
                            center_point=(tx, ty, tz),
                            normal=normal
                        )
            
            print(f"Number of valid points in {csv_basename}: {valid_points}/{len(df)}")
            
            # Step 5: Save new CSV to output directory
            output_csv_path = os.path.join(self.output_csv_dir, csv_basename)
            df.to_csv(output_csv_path, index=False, float_format='%.4f')
            print(f"New CSV file saved: {output_csv_path}")
            
            # Step 6: Calculate mean values of step columns and summarize
            step_means = df[step_cols].mean()
            summary_row = {'CSV_File_Name': csv_basename, 'MRC_Matching_Prefix': csv_prefix}
            for s, col in zip(self.sample_steps, step_cols):
                summary_row[f'step_{s}_mean'] = step_means[col]
            self.summary_data.append(summary_row)
            
        except Exception as e:
            print(f"Failed to process {csv_basename}: {str(e)}")
            return

    def process_all_csvs(self):
        """Process all CSV files in input directory"""
        # Get all CSV files
        csv_files = [f for f in os.listdir(self.input_csv_dir) if f.endswith('.csv')]
        if not csv_files:
            raise ValueError(f"No CSV files found in input directory {self.input_csv_dir}")
        
        print(f"Total {len(csv_files)} CSV files found for processing")
        print(f"MRC matching directory: {self.mrc_dir}")
        
        # Iterate through each CSV file for processing
        for csv_file in csv_files:
            self.process_single_csv(os.path.join(self.input_csv_dir, csv_file))
        
        # Save summarized mean values to CSV
        if self.summary_data:
            summary_df = pd.DataFrame(self.summary_data)
            # Adjust column order: file name and MRC prefix first, then step means
            col_order = ['CSV_File_Name', 'MRC_Matching_Prefix'] + [f'step_{s}_mean' for s in self.sample_steps]
            summary_df = summary_df[col_order]
            summary_df.to_csv(self.summary_csv_path, index=False, float_format='%.4f')
            print(f"=====================================")
            print(f"Summary file of mean values saved: {self.summary_csv_path}")
        else:
            print(f"No valid data available for generating summary file")

# ==================== Execution Entry (No manual path modification required) ====================
if __name__ == "__main__":
    # Fixed path configuration (modify as needed)
    MRC_DIR = "/nfsstorage/minghan/ET/Mito/202505_IBPHR/isonet_warp2_250530_Mito11/tomoset/grayvalue_202512/region_normalized_mrcs-1"
    INPUT_CSV_DIR = "/nfsstorage/minghan/ET/Mito/202505_IBPHR/isonet_warp2_250530_Mito11/tomoset/grayvalue_202512/cristae_csvs-1"
    OUTPUT_CSV_DIR = "/nfsstorage/minghan/ET/Mito/202505_IBPHR/isonet_warp2_250530_Mito11/tomoset/grayvalue_202512/cristae_csvs-p-5"
    SUMMARY_CSV_PATH = "/nfsstorage/minghan/ET/Mito/202505_IBPHR/isonet_warp2_250530_Mito11/tomoset/grayvalue_202512/cristae_csvs-p-5/junzhi.csv"

    # Initialize and execute full workflow
    analyzer = CSVBasedWeightedAnalyzer(
        mrc_dir=MRC_DIR,
        input_csv_dir=INPUT_CSV_DIR,
        output_csv_dir=OUTPUT_CSV_DIR,
        summary_csv_path=SUMMARY_CSV_PATH
    )
    analyzer.process_all_csvs()
    
    print("All CSV files processed successfully!")