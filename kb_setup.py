import boto3, json, time, re
R="us-east-1"; A="044900638655"; S="e79306d0"
POL=f"udacity-agentcore-policy-docs-{A}-{S}"; VEC=f"udacity-agentcore-vectors-{A}-{S}"
iam=boto3.client("iam"); ba=boto3.client("bedrock-agent",region_name=R)
RN="novamart-kb-role"
try:
    iam.create_role(RoleName=RN,AssumeRolePolicyDocument=json.dumps({"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"bedrock.amazonaws.com"},"Action":"sts:AssumeRole"}]}))
except iam.exceptions.EntityAlreadyExistsException: pass
iam.put_role_policy(RoleName=RN,PolicyName="kb",PolicyDocument=json.dumps({"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":["bedrock:InvokeModel"],"Resource":"*"},
 {"Effect":"Allow","Action":["s3:GetObject","s3:ListBucket"],"Resource":[f"arn:aws:s3:::{POL}",f"arn:aws:s3:::{POL}/*"]},
 {"Effect":"Allow","Action":["s3vectors:*"],"Resource":"*"}]}))
role=iam.get_role(RoleName=RN)["Role"]["Arn"]; print("role",role); time.sleep(15)
ids={}
for t in ["returns","shipping","warranty"]:
    kb=ba.create_knowledge_base(name=f"novamart-{t}-policy-kb",roleArn=role,
      knowledgeBaseConfiguration={"type":"VECTOR","vectorKnowledgeBaseConfiguration":{"embeddingModelArn":f"arn:aws:bedrock:{R}::foundation-model/amazon.titan-embed-text-v2:0"}},
      storageConfiguration={"type":"S3_VECTORS","s3VectorsConfiguration":{"vectorBucketArn":f"arn:aws:s3vectors:{R}:{A}:bucket/{VEC}","indexName":f"{t}-policy-index"}})["knowledgeBase"]
    k=kb["knowledgeBaseId"]
    while ba.get_knowledge_base(knowledgeBaseId=k)["knowledgeBase"]["status"]=="CREATING": time.sleep(3)
    ds=ba.create_data_source(knowledgeBaseId=k,name=f"{t}-docs",dataSourceConfiguration={"type":"S3","s3Configuration":{"bucketArn":f"arn:aws:s3:::{POL}","inclusionPrefixes":[f"policies/{t}/"]}})["dataSource"]["dataSourceId"]
    j=ba.start_ingestion_job(knowledgeBaseId=k,dataSourceId=ds)["ingestionJob"]["ingestionJobId"]
    while (st:=ba.get_ingestion_job(knowledgeBaseId=k,dataSourceId=ds,ingestionJobId=j)["ingestionJob"]["status"]) not in("COMPLETE","FAILED"): time.sleep(5)
    print(t,k,st); ids[t.upper()+"_KB_ID"]=k
env=open(".env").read()
for key,v in ids.items():
    env=re.sub(rf"^{key}=.*$",f"{key}={v}",env,flags=re.M) if re.search(rf"^{key}=",env,re.M) else env+f"\n{key}={v}"
open(".env","w").write(env); print(ids)
