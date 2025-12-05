"""SVM attribute extraction"""
import logging
import numpy as np
from typing import Dict, List


logger = logging.getLogger(__name__)


def extract_svm_attributes(ovo_model, implementation_name: str) -> Dict:
    """
    Extract comprehensive SVM attributes from OvO model

    Args:
        ovo_model: OvOMulticlassSVM instance
        implementation_name: 'sklearn' or 'custom'

    Returns:
        Dictionary containing attributes for all binary classifiers
    """
    logger.info(f"Extracting attributes from {implementation_name} model")

    attributes = {
        'implementation': implementation_name,
        'num_binary_classifiers': len(ovo_model.classifiers),
        'classifiers': []
    }

    all_support_vectors = []
    margin_widths = []

    for (class_i, class_j), clf in ovo_model.get_all_classifiers().items():
        w, b = clf.get_hyperplane_params()
        sv = clf.get_support_vectors()
        margin = clf.get_margin_width()
        num_sv = clf.get_num_support_vectors()

        classifier_attrs = {
            'class_pair': (int(class_i), int(class_j)),
            'hyperplane': {
                'weights': w.tolist(),
                'bias': float(b),
                'norm': float(np.linalg.norm(w))
            },
            'margin_width': float(margin),
            'support_vectors': {
                'count': int(num_sv),
                'coordinates': sv.tolist()
            }
        }

        attributes['classifiers'].append(classifier_attrs)
        all_support_vectors.append(sv)
        margin_widths.append(margin)

        logger.debug(f"Classifier {class_i} vs {class_j}: {num_sv} SVs, "
                    f"margin={margin:.4f}")

    attributes['total_unique_support_vectors'] = len(
        np.unique(np.vstack(all_support_vectors), axis=0)
    )
    attributes['average_margin_width'] = float(np.mean(margin_widths))
    attributes['min_margin_width'] = float(np.min(margin_widths))
    attributes['max_margin_width'] = float(np.max(margin_widths))

    logger.info(f"Extracted: {attributes['num_binary_classifiers']} classifiers, "
                f"{attributes['total_unique_support_vectors']} unique SVs")

    return attributes


def print_attributes_summary(attributes: Dict):
    """Print summary of SVM attributes"""
    print(f"\n{'='*60}")
    print(f"SVM Attributes - {attributes['implementation'].upper()}")
    print(f"{'='*60}")
    print(f"Binary Classifiers: {attributes['num_binary_classifiers']}")
    print(f"Total Unique SVs: {attributes['total_unique_support_vectors']}")
    print(f"Avg Margin Width: {attributes['average_margin_width']:.4f}")
    print(f"Min Margin Width: {attributes['min_margin_width']:.4f}")
    print(f"Max Margin Width: {attributes['max_margin_width']:.4f}")

    print(f"\nPer-Classifier Details:")
    print(f"{'-'*60}")
    for clf_attr in attributes['classifiers']:
        pair = clf_attr['class_pair']
        print(f"Classes {pair[0]} vs {pair[1]}:")
        print(f"  Support Vectors: {clf_attr['support_vectors']['count']}")
        print(f"  Margin Width: {clf_attr['margin_width']:.4f}")
        print(f"  Hyperplane: ||w||={clf_attr['hyperplane']['norm']:.4f}, "
              f"b={clf_attr['hyperplane']['bias']:.4f}")
