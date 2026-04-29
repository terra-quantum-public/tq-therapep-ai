# Copyright (c) 2025 Roman Ellerbrock
# All rights reserved.

"""TheraPep-AI: Therapeutic peptide function prediction from sequences."""

from importlib import metadata

from .data import (
    AA_AROMATIC as AA_AROMATIC,
)
from .data import (
    AA_CHARGE as AA_CHARGE,
)
from .data import (
    AA_CYSTEINE as AA_CYSTEINE,
)
from .data import (
    AA_GLYCINE as AA_GLYCINE,
)
from .data import (
    AA_HBOND_ACCEPTOR as AA_HBOND_ACCEPTOR,
)
from .data import (
    AA_HBOND_DONOR as AA_HBOND_DONOR,
)
from .data import (
    AA_HELIX_PROPENSITY as AA_HELIX_PROPENSITY,
)
from .data import (
    AA_HYDROPHOBICITY as AA_HYDROPHOBICITY,
)
from .data import (
    AA_POLARITY as AA_POLARITY,
)
from .data import (
    AA_PROLINE as AA_PROLINE,
)
from .data import (
    AA_PROPERTY_VECTORS as AA_PROPERTY_VECTORS,
)
from .data import (
    AA_SHEET_PROPENSITY as AA_SHEET_PROPENSITY,
)
from .data import (
    AA_SIZE_CATEGORY as AA_SIZE_CATEGORY,
)
from .data import (
    AA_TO_IDX as AA_TO_IDX,
)
from .data import (
    AA_TURN_PROPENSITY as AA_TURN_PROPENSITY,
)
from .data import (
    AA_VOLUME as AA_VOLUME,
)
from .data import (
    AMINO_ACIDS as AMINO_ACIDS,
)
from .data import (
    CLASS_HIERARCHY as CLASS_HIERARCHY,
)
from .data import (
    CLASS_MARKOV_MIN_SAMPLES as CLASS_MARKOV_MIN_SAMPLES,
)
from .data import (
    DIFFUSION_VOCAB_SIZE as DIFFUSION_VOCAB_SIZE,
)
from .data import (
    EOS_TOKEN_ID as EOS_TOKEN_ID,
)
from .data import (
    FUNCTION_LABELS as FUNCTION_LABELS,
)
from .data import (
    IDX_TO_AA as IDX_TO_AA,
)
from .data import (
    LABEL_HIERARCHY as LABEL_HIERARCHY,
)
from .data import (
    MASK_TOKEN_ID as MASK_TOKEN_ID,
)
from .data import (
    NUM_AA_PROPERTIES as NUM_AA_PROPERTIES,
)
from .data import (
    NUM_AMINO_ACIDS as NUM_AMINO_ACIDS,
)
from .data import (
    NUM_LABELS as NUM_LABELS,
)
from .data import (
    PAD_TOKEN_ID as PAD_TOKEN_ID,
)
from .data import (
    PeptideDataset as PeptideDataset,
)
from .data import (
    compute_file_hash as compute_file_hash,
)
from .data import (
    create_dataloaders as create_dataloaders,
)
from .data import (
    encode_sequence as encode_sequence,
)
from .data import (
    encode_sequence_enhanced as encode_sequence_enhanced,
)
from .data import (
    encode_sequence_tokens as encode_sequence_tokens,
)
from .data import (
    get_dataset_info as get_dataset_info,
)
from .data import (
    get_encoding_dim as get_encoding_dim,
)
from .data import (
    get_markov_fallback_class as get_markov_fallback_class,
)
from .data import (
    load_data as load_data,
)
from .data import (
    load_split_data as load_split_data,
)
from .data import (
    parse_label_encoding as parse_label_encoding,
)
from .data import (
    propagate_hierarchical_labels as propagate_hierarchical_labels,
)
from .data import (
    sequence_to_tokens as sequence_to_tokens,
)
from .data import (
    tokens_to_sequence as tokens_to_sequence,
)
from .evaluate import (
    evaluate_model as evaluate_model,
)
from .evaluate import (
    print_metrics as print_metrics,
)
from .model import (
    LabelEmbeddingCNN as LabelEmbeddingCNN,
)
from .model import (
    LabelEmbeddingHead as LabelEmbeddingHead,
)
from .model import (
    LabelEmbeddingWrapper as LabelEmbeddingWrapper,
)
from .model import (
    MultiModel as MultiModel,
)
from .model import (
    PeptideCNN as PeptideCNN,
)
from .model import (
    PeptideCNN2D as PeptideCNN2D,
)
from .model import (
    PeptideCNN2DPairwise as PeptideCNN2DPairwise,
)
from .model import (
    PeptideCNNAttention as PeptideCNNAttention,
)
from .model import (
    PeptideCNNDilated as PeptideCNNDilated,
)
from .model import (
    PeptideCNNSequential as PeptideCNNSequential,
)
from .model import (
    PeptideCNNSparse as PeptideCNNSparse,
)
from .model import (
    PeptideCNNStreams as PeptideCNNStreams,
)
from .model import (
    PeptideMLP as PeptideMLP,
)
from .model import (
    PeptideResNet as PeptideResNet,
)
from .model import (
    PeptideTransformer as PeptideTransformer,
)
from .model import (
    PeptideTransformerEncoder as PeptideTransformerEncoder,
)
from .model import (
    SqueezeExcitation as SqueezeExcitation,
)
from .model import (
    TPpredLECopy as TPpredLECopy,
)
from .model import (
    get_model as get_model,
)
from .motifs import (
    MotifDataset as MotifDataset,
)
from .motifs import (
    MotifVocabulary as MotifVocabulary,
)
from .motifs import (
    create_motif_dataloaders as create_motif_dataloaders,
)
from .motifs import (
    encode_sequence_motifs as encode_sequence_motifs,
)
from .motifs import (
    find_common_motifs as find_common_motifs,
)
from .postprocess import (
    ANCHOR_LABELS as ANCHOR_LABELS,
)
from .postprocess import (
    BACTERIAL_SUBLABELS as BACTERIAL_SUBLABELS,
)
from .postprocess import (
    CANCER_SUBLABELS as CANCER_SUBLABELS,
)
from .postprocess import (
    CORE_LABELS as CORE_LABELS,
)
from .postprocess import (
    GRAM_SUBLABELS as GRAM_SUBLABELS,
)
from .postprocess import (
    OTHER_LABELS as OTHER_LABELS,
)
from .postprocess import (
    PARASITE_SUBLABELS as PARASITE_SUBLABELS,
)
from .postprocess import (
    PARENT_MAP as PARENT_MAP,
)
from .postprocess import (
    RARE_SPECIFIC_LABELS as RARE_SPECIFIC_LABELS,
)
from .postprocess import (
    VIRUS_SUBLABELS as VIRUS_SUBLABELS,
)
from .postprocess import (
    LabelPostProcessor as LabelPostProcessor,
)
from .postprocess import (
    PostProcessConfig as PostProcessConfig,
)
from .postprocess import (
    create_probs_dict as create_probs_dict,
)
from .postprocess import (
    default_postprocessor as default_postprocessor,
)
from .postprocess import (
    filter_predictions as filter_predictions,
)
from .predict import (
    parse_fasta as parse_fasta,
)
from .predict import (
    predict_sequences as predict_sequences,
)
from .statistics import (
    AAFrequencyStats as AAFrequencyStats,
)
from .statistics import (
    ClassStatistics as ClassStatistics,
)
from .statistics import (
    DipeptideStats as DipeptideStats,
)
from .statistics import (
    GeneratorConfig as GeneratorConfig,
)
from .statistics import (
    LengthStats as LengthStats,
)
from .statistics import (
    NegativeSequenceGenerator as NegativeSequenceGenerator,
)
from .statistics import (
    PeptideStatistics as PeptideStatistics,
)
from .statistics import (
    PositionAAStats as PositionAAStats,
)
from .statistics import (
    PositionDipeptideStats as PositionDipeptideStats,
)
from .statistics import (
    SkipGramStats as SkipGramStats,
)
from .statistics import (
    compute_aa_frequency as compute_aa_frequency,
)
from .statistics import (
    compute_class_statistics as compute_class_statistics,
)
from .statistics import (
    compute_dipeptide_stats as compute_dipeptide_stats,
)
from .statistics import (
    compute_length_stats as compute_length_stats,
)
from .statistics import (
    compute_position_aa_stats as compute_position_aa_stats,
)
from .statistics import (
    compute_position_dipeptide_stats as compute_position_dipeptide_stats,
)
from .statistics import (
    compute_skipgram_stats as compute_skipgram_stats,
)
from .statistics import (
    generate_mixed_negative_set as generate_mixed_negative_set,
)
from .statistics import (
    generate_negative_set as generate_negative_set,
)
from .train import (
    train_epoch as train_epoch,
)
from .train import (
    validate as validate,
)

VERSION = metadata.version("tq-therapep-ai")
