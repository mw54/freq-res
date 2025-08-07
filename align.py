import torch
import matplotlib.pyplot as plt
import plot

def compute_similarity(x: torch.Tensor, y: torch.Tensor, sensitivity: float, eps: float) -> torch.Tensor:
    """
    Compute Fisher-transformed cosine similarities between two tensor sets.
    
    The Fisher transformation (atanh) of cosine similarity provides better numerical
    properties for dynamic programming alignment, especially near similarity values of ±1.
    
    Args:
        x: First tensor set [n, d]
        y: Second tensor set [m, d]  
        sensitivity: Scale factor for Fisher transformation (higher = more sensitive to differences)
        eps: Small value to avoid numerical issues at cosine similarity boundaries
        
    Returns:
        Similarity matrix [n, m] with Fisher-transformed cosine similarities
    """
    # Vectorized cosine similarity computation between all pairs
    # x.unsqueeze(1): [n, 1, d], y.unsqueeze(0): [1, m, d] -> broadcasts to [n, m, d]
    cos_sim = torch.cosine_similarity(x.unsqueeze(1), y.unsqueeze(0), dim=2)
    
    # Clamp to avoid numerical issues at boundaries (cos_sim ∈ [-1+eps, 1-eps])
    cos_sim = torch.clamp(cos_sim, eps - 1, 1 - eps)
    
    # Fisher transformation: atanh(cos_sim) * sensitivity
    # atanh maps [-1,1] to [-∞,∞], providing unbounded similarity scores
    sim = torch.atanh(cos_sim) * sensitivity

    return sim

class NeedlemanWunsch:
    """
    Needleman-Wunsch global sequence alignment for spectral-temporal tokens.
    
    Uses Fisher-transformed cosine similarity as the scoring function, which is
    well-suited for high-dimensional spectral features. The algorithm finds the
    optimal global alignment between response (recorded) and reference (original)
    audio token sequences.
    """
    
    def __init__(self, response: torch.Tensor, reference: torch.Tensor, sensitivity: float = 1.0, gap: float = -1.0, eps: float = 1e-4):
        """
        Initialize Needleman-Wunsch aligner with Fisher-transformed cosine similarity.
        
        Args:
            response: Response (recorded) tensor [n, d] - query sequence
            reference: Reference (original) tensor [m, d] - target sequence
            sensitivity: Scale factor for Fisher transformation (default: 1.0)
            gap: Gap penalty for insertions/deletions (default: 0.0, recommended for cosine similarity)
            eps: Numerical stability parameter for Fisher transformation (default: 1e-4)
        """
        assert response.ndim == reference.ndim == 2, "Both tensors must be 2D"
        assert response.size(1) == reference.size(1), "Feature dimensions must match"
        
        self.response = response.float()
        self.reference = reference.float()
        self.gap = gap
        self.n, self.m = len(response), len(reference)  # Sequence lengths
        
        # Precompute Fisher-transformed similarity matrix [n, m]
        # Higher values indicate better matches between response[i] and reference[j]
        self.similarities = compute_similarity(self.response, self.reference, sensitivity, eps)
        
        # Initialize dynamic programming tables
        self.scores = torch.zeros((self.n + 1, self.m + 1), dtype=torch.float)  # DP scores
        self.moves = torch.zeros((self.n + 1, self.m + 1, 2), dtype=torch.long)  # Backtrack moves
        
        # Move deltas: [horizontal, vertical, diagonal] corresponding to [deletion, insertion, match]
        self.deltas = torch.tensor([[0, 1], [1, 0], [1, 1]], dtype=torch.long)

    def align(self) -> 'NeedlemanWunsch':
        """
        Perform dynamic programming alignment using Needleman-Wunsch algorithm.
        
        Fills the DP table where scores[i,j] represents the optimal alignment score
        for the first i response tokens and first j reference tokens.
        
        Returns:
            Self for method chaining
        """
        # Base case: aligning empty sequences has score 0
        self.scores[0, 0] = 0.0

        # Initialize gap penalties for first row/column
        # First row: align empty response with reference[0:j] (j insertions)
        self.scores[1:, 0] = torch.arange(1, self.n + 1) * self.gap
        # First column: align response[0:i] with empty reference (i deletions)  
        self.scores[0, 1:] = torch.arange(1, self.m + 1) * self.gap
        
        # Store corresponding moves for backtracking
        self.moves[1:, 0] = self.deltas[1]  # Vertical moves (insertions)
        self.moves[0, 1:] = self.deltas[0]  # Horizontal moves (deletions)
        
        # Fill DP table using recurrence relation
        for i in range(1, self.n + 1):
            for j in range(1, self.m + 1):
                # Three possible moves to reach cell (i,j):
                candidates = torch.stack([
                    self.scores[i, j-1] + self.gap,      # Left: deletion (gap in response)
                    self.scores[i-1, j] + self.gap,      # Up: insertion (gap in reference)  
                    self.scores[i-1, j-1] + self.similarities[i-1, j-1]  # Diagonal: match/mismatch
                ])
                
                # Select best move with random tie-breaking for reproducibility
                max_val = candidates.max()
                best_moves = (candidates == max_val).nonzero(as_tuple=False).flatten()
                selected = best_moves[torch.randint(len(best_moves), (1,))]
                
                # Store optimal score and corresponding move
                self.scores[i, j] = max_val
                self.moves[i, j] = self.deltas[selected]
        
        return self

    def backtrack(self) -> torch.Tensor:
        """
        Backtrack through DP table to find optimal alignment path.
        
        Starting from bottom-right corner, follows the stored moves to reconstruct
        the optimal alignment. Only returns matched pairs (diagonal moves) where
        both sequences advance simultaneously.
        
        Returns:
            Tensor [k, 2] of matched index pairs [response_index, reference_index]
            Only includes actual matches, not gaps
        """
        i = self.n  # Start from bottom-right corner
        j = self.m
        matches = list()
        
        # Follow moves backward until reaching origin
        while i > 0 or j > 0:
            mi, mj = self.moves[i, j]  # Get stored move at current position
            
            # If diagonal move (match), record the aligned pair
            if mi == mj == 1:
                matches.append([i - 1, j - 1])  # Convert to 0-indexed
            
            # Move to previous cell according to stored move
            i -= mi
            j -= mj
        
        # Reverse list to get forward-time alignment and convert to tensor
        return torch.tensor(matches[::-1], dtype=torch.long)
    
    def visualize(self) -> tuple[plt.Figure, plt.Axes]:
        """
        Visualize the alignment by showing power profiles of both sequences.
        
        Creates a two-panel plot showing the power (sum of spectral features) over time
        for both response and reference sequences. Matched regions are colored blue,
        while gaps are colored grey. This helps visualize the quality of alignment.
        
        Returns:
            (figure, axes) tuple containing the alignment visualization
        """
        i = self.n  # Start from end of sequences
        j = self.m
        res_power = list()    # Response sequence power values
        ref_power = list()    # Reference sequence power values  
        colors = list()       # Colors indicating match/gap status
        
        # Walk through alignment path and collect power values
        while i > 0 or j > 0:
            mi, mj = self.moves[i, j]
            
            # Add response power (or 0 if gap)
            if mi == 1:
                res_power.append(self.response[i - 1].sum())  # Sum across frequency dimension
            else:
                res_power.append(0)  # Gap in response
            
            # Add reference power (or 0 if gap)
            if mj == 1:
                ref_power.append(self.reference[j - 1].sum())  # Sum across frequency dimension
            else:
                ref_power.append(0)  # Gap in reference
            
            # Color coding: blue for matches, grey for gaps
            if mi == 1 and mj == 1:
                colors.append("cornflowerblue")  # Match (diagonal move)
            else:
                colors.append("grey")            # Gap (horizontal/vertical move)
            
            # Move to previous position
            i -= mi
            j -= mj
        
        # Convert to tensors and reverse to get chronological order
        res_power = torch.tensor(res_power[::-1], dtype=torch.float)
        ref_power = torch.tensor(ref_power[::-1], dtype=torch.float)
        colors = colors[::-1]

        # Create two-panel visualization
        fig, axes = plt.subplots(2, 1)
        plot.power(res_power, colors, "Response", axes[0])
        plot.power(ref_power, colors, "Reference", axes[1])
        fig.tight_layout()
        return fig, axes

# Example usage and testing
if __name__ == "__main__":
    # Create sample data for testing
    torch.manual_seed(42)
    response = torch.randn(10, 64)  # 10 time steps, 64 frequency features
    reference = torch.randn(12, 64)   # 12 time steps, 64 frequency features
    
    # Perform alignment
    aligner = NeedlemanWunsch(response, reference)
    aligner.align()
    
    # Get alignment results
    matches = aligner.backtrack()
    print(matches)
