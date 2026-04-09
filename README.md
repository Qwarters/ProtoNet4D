# ProtoNet4D
Abstract—4D point cloud semantic segmentation provides
comprehensive semantic and motion understanding but relies
on costly dense annotations. Meanwhile, conventional few-shot
3D segmentation alleviates the annotation burden but remains
motion-agnostic, failing to distinguish dynamic states. To bridge
this gap, we introduce a novel task: Few-shot 4D Point Cloud
Semantic Segmentation, which leverages sparse samples to simultaneously segment unseen categories and perceive their motion
states. However, directly extending few-shot learning to 4D scenes
confronts two core issues: i) standard backbones lack the feature
affinity required to cluster intra-class variations under limited
supervision, resulting in semantic prototypes pollution that struggles to generalize to novel categories; and ii) the inherent sparsity
of motion states within a single episode prevents the generation
of valid dynamic prototypes, rendering the model incapable of
identifying moving instances in the unseen scenes. To address
these issues, we propose an unified framework that comprises two
parallel branches. Specifically, the Category Prototype Segmentation Branch redesigns the semantic backbone into an Affinity
RandLA architecture, prioritizing semantic affinity over rigid
geometric locality to extract robust category prototypes. In parallel, a Semantic-guided Motion Segmentation Branch constructs
a cross-episode Motion Memory Bank, leveraging accumulated
priors to infer dynamic states for novel objects even when motion
instances are absent in the current support set. Furthermore, a
Semantic-Motion Enhanced Learning strategy consolidates the
representations to ensure both semantic fidelity and motion
distinctiveness. Extensive experiments on the SemanticKITTI and
nuScenes datasets demonstrate the effectiveness of the proposed
framework across various few-shot settings in complex dynamic
outdoor environments.
![framework](https://github.com/user-attachments/assets/b5a13ace-08fb-42d5-89f4-ae39756b0809)
