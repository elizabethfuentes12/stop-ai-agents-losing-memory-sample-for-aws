from aws_cdk import Aws, CfnOutput, RemovalPolicy, Stack, aws_bedrockagentcore as agentcore, aws_s3vectors as s3vectors
from constructs import Construct

# One S3 Vectors index per memory type for the selective-memory extractor (Mechanism B).
EXTRACTOR_INDEXES = ["selective-facts", "selective-prefs", "selective-summary", "selective-episodes"]


class AgentCoreStack(Stack):
    """Stack for Demo 04, AgentCore Memory (4 strategies) + S3 Vectors extractor indexes.

    Native CloudFormation resources. Account and region are resolved at deploy time
    from the active credentials.
    """

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        vector_bucket = s3vectors.CfnVectorBucket(
            self, "VectorBucket",
            vector_bucket_name=f"agent-memory-demo-vectors-{Aws.ACCOUNT_ID}",
        )
        for index_name in EXTRACTOR_INDEXES:
            index = s3vectors.CfnIndex(
                self, "Index" + "".join(word.capitalize() for word in index_name.split("-")),
                vector_bucket_name=vector_bucket.vector_bucket_name,
                index_name=index_name,
                data_type="float32",
                dimension=1024,
                distance_metric="cosine",
            )
            index.add_resource_dependency(vector_bucket)
            index.apply_removal_policy(RemovalPolicy.DESTROY)
        vector_bucket.apply_removal_policy(RemovalPolicy.DESTROY)

        # Strategy names and reflection namespace match what the demo code reads back by name.
        memory = agentcore.CfnMemory(
            self, "AgentCoreMemory",
            name="SelectiveMemoryDemo",
            description="Selective-memory demo, 4 built-in strategies",
            event_expiry_duration=7,
            memory_strategies=[
                agentcore.CfnMemory.MemoryStrategyProperty(
                    semantic_memory_strategy=agentcore.CfnMemory.SemanticMemoryStrategyProperty(name="facts")),
                agentcore.CfnMemory.MemoryStrategyProperty(
                    user_preference_memory_strategy=agentcore.CfnMemory.UserPreferenceMemoryStrategyProperty(name="preferences")),
                agentcore.CfnMemory.MemoryStrategyProperty(
                    summary_memory_strategy=agentcore.CfnMemory.SummaryMemoryStrategyProperty(name="tripSummary")),
                agentcore.CfnMemory.MemoryStrategyProperty(
                    episodic_memory_strategy=agentcore.CfnMemory.EpisodicMemoryStrategyProperty(
                        name="episodes",
                        reflection_configuration=agentcore.CfnMemory.EpisodicReflectionConfigurationInputProperty(
                            namespaces=["/strategies/{memoryStrategyId}/actors/{actorId}"],
                        ),
                    )),
            ],
        )
        memory.apply_removal_policy(RemovalPolicy.DESTROY)

        CfnOutput(self, "VectorBucketName",
                  value=vector_bucket.vector_bucket_name,
                  description="Set as VECTOR_BUCKET in the demo .env file")

        CfnOutput(self, "AgentCoreMemoryName",
                  value="SelectiveMemoryDemo",
                  description="Set as AGENTCORE_MEMORY_NAME in the demo .env file")

        CfnOutput(self, "AgentCoreMemoryId",
                  value=memory.attr_memory_id,
                  description="The full AgentCore memory ID (includes the suffix)")
