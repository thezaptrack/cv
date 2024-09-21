import sieve

file = sieve.File(url="https://github.com/thezaptrack/website/raw/main/11sec.mp4")
model_type = "large"
prompts = [object Object]
debug_masks = True
multimask_output = False
bbox_tracking = True
pixel_confidences = True
start_frame = 0
end_frame = 0
preview = False

sam2 = sieve.function.get("sieve/sam2")
output = sam2.run(file, model_type, prompts, debug_masks, multimask_output, bbox_tracking, pixel_confidences, start_frame, end_frame, preview)

print(output)