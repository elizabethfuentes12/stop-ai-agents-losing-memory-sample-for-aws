from aws_cdk import Aws, CfnOutput, RemovalPolicy, Stack, aws_dynamodb as dynamodb, aws_s3vectors as s3vectors
from constructs import Construct


class VectorStoreStack(Stack):
    """Stack for Demo 02, S3 Vectors bucket+index and DynamoDB table+vector-index.

    Native CloudFormation resources. Account and region are resolved at deploy time
    from the active credentials.
    """

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        index_name = "traveler-memories"

        vector_bucket = s3vectors.CfnVectorBucket(
            self, "VectorBucket",
            vector_bucket_name=f"agent-memory-demo-vectors-{Aws.ACCOUNT_ID}",
        )
        vector_index = s3vectors.CfnIndex(
            self, "VectorIndex",
            vector_bucket_name=vector_bucket.vector_bucket_name,
            index_name=index_name,
            data_type="float32",
            dimension=1024,
            distance_metric="cosine",
        )
        vector_index.add_resource_dependency(vector_bucket)

        table = dynamodb.CfnTable(
            self, "MemoryTable",
            table_name="agent-memory-demo-ddb",
            billing_mode="PAY_PER_REQUEST",
            key_schema=[dynamodb.CfnTable.KeySchemaProperty(attribute_name="memory_key", key_type="HASH")],
            attribute_definitions=[
                dynamodb.CfnTable.AttributeDefinitionProperty(attribute_name="memory_key", attribute_type="S"),
            ],
            vector_indexes=[dynamodb.CfnTable.VectorIndexProperty(
                index_name="memory-vector-index",
                vector_attribute=dynamodb.CfnTable.VectorAttributeProperty(attribute_name="embedding"),
                dimensions=1024,
                distance_function="COSINE",
                projection=dynamodb.CfnTable.ProjectionProperty(projection_type="ALL"),
            )],
        )

        for resource in (vector_bucket, vector_index, table):
            resource.apply_removal_policy(RemovalPolicy.DESTROY)

        CfnOutput(self, "VectorBucketName",
                  value=vector_bucket.vector_bucket_name,
                  description="Set as VECTOR_BUCKET in the demo .env file")

        CfnOutput(self, "VectorIndexName",
                  value=index_name,
                  description="Set as VECTOR_INDEX in the demo .env file")

        CfnOutput(self, "DynamoDBTableName",
                  value=table.ref,
                  description="Set as DYNAMODB_TABLE in the demo .env file")
