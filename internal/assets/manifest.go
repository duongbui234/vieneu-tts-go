// Package assets finds the model files in the local cache and downloads the
// pinned upstream versions of them on request.
package assets

import (
	"fmt"
	"path/filepath"
)

// The commit and the release tag fix the bytes behind every URL. All sizes and
// SHA-256 values below belong to them, so they can only change together.
const (
	hfBase     = "https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/b5daee790bf7f94da74232259b4d8388dd2b80a7/"
	seaG2PBase = "https://github.com/pnnbao97/sea-g2p/releases/download/v0.13.1/"
)

const (
	voicesDirName       = "voices"
	customVoicesDirName = "custom-voices"
)

// AssetSpec is one pinned upstream file. RelPath is slash-separated and
// relative to the cache home.
type AssetSpec struct {
	ID, RelPath, URL, SHA256 string
	Size                     int64
}

func (s AssetSpec) pathIn(home string) string {
	return filepath.Join(home, filepath.FromSlash(s.RelPath))
}

// assetSet is every pinned file for one model variant.
type assetSet struct {
	model, dict, speakerEncoder AssetSpec
	voices                      []AssetSpec
}

// core is what speech with a preset voice needs; only cloning needs the
// speaker encoder too.
func (s assetSet) core() []AssetSpec {
	return append([]AssetSpec{s.model, s.dict}, s.voices...)
}

func pinnedSet(variant string) (assetSet, error) {
	set := assetSet{dict: dictSpec, speakerEncoder: speakerEncoderSpec, voices: voiceSpecs()}
	switch variant {
	case "", "q8_0":
		set.model = modelQ8Spec
	case "bf16":
		set.model = modelBF16Spec
	default:
		return assetSet{}, fmt.Errorf("vieneu: unknown model variant %q (want \"q8_0\" or \"bf16\")", variant)
	}
	return set, nil
}

// PresetVoiceIDs lists the pinned preset voices in alphabetical order.
func PresetVoiceIDs() []string {
	ids := make([]string, len(presetVoices))
	for i, v := range presetVoices {
		ids[i] = v.id
	}
	return ids
}

func voiceSpecs() []AssetSpec {
	specs := make([]AssetSpec, 0, 2*len(presetVoices))
	add := func(id, file, sum string, size int64) {
		rel := voicesDirName + "/" + id + "/" + file
		specs = append(specs, AssetSpec{ID: rel, RelPath: rel, URL: hfBase + "gguf/" + rel, SHA256: sum, Size: size})
	}
	for _, v := range presetVoices {
		add(v.id, "ref_codes.txt", v.refSHA256, v.refSize)
		add(v.id, "speaker.emb.txt", v.embSHA256, v.embSize)
	}
	return specs
}

var (
	modelQ8Spec = AssetSpec{
		ID:      "vieneu-v3-turbo-q8_0.gguf",
		RelPath: "vieneu-v3-turbo-q8_0.gguf",
		URL:     hfBase + "gguf/vieneu-v3-turbo-q8_0.gguf",
		SHA256:  "a60569e5d7dd6f24cbb7bb2e7c472bb988ad19563a4e78f0cc67cc53fd189bb4",
		Size:    187917664,
	}
	modelBF16Spec = AssetSpec{
		ID:      "vieneu-v3-turbo-bf16.gguf",
		RelPath: "vieneu-v3-turbo-bf16.gguf",
		URL:     hfBase + "gguf/vieneu-v3-turbo-bf16.gguf",
		SHA256:  "c9c23d51989382e27730077c2373023bcfb0891db63a1efec97fd73b4bd6b7dc",
		Size:    292024704,
	}
	dictSpec = AssetSpec{
		ID:      "sea_g2p.bin",
		RelPath: "sea_g2p.bin",
		URL:     seaG2PBase + "sea_g2p.bin",
		SHA256:  "4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096",
		Size:    62829820,
	}
	speakerEncoderSpec = AssetSpec{
		ID:      "speaker_encoder.onnx",
		RelPath: "speaker_encoder.onnx",
		URL:     hfBase + "speaker_encoder.onnx",
		SHA256:  "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73",
		Size:    28303423,
	}
)

var presetVoices = []struct {
	id        string
	refSize   int64
	refSHA256 string // ref_codes.txt
	embSize   int64
	embSHA256 string // speaker.emb.txt
}{
	{
		"adam",
		2426, "fcbdcd6208768abfe843dd2be76ddaab41439319063c57a7f7337e7f1bf0ae31",
		2232, "c5c036de55f8b3d85e457cded1194a4a34b1fe3cb58ffefd7a068588ddac359c",
	},
	{
		"adam_bua",
		5811, "31689128ddb421780ee146e6c0df5e8d0b54e6b370042f721bb816ac1d55f1a2",
		2214, "857cc3c5efac88ccad9424c381749a89db1944f7825486779d51001671f2634f",
	},
	{
		"anh_khoi",
		3373, "d5f29595ee58520b3b2ed500326ad7c4a1c673a9ec6a40e2c6a51bce2e94f08a",
		2211, "37712a86e25ba1301051a23cdf8eab06097b549c3005d8d4bc9a7702202bb55c",
	},
	{
		"doan_trang",
		3647, "001ca36e9d4b8aa73c81e7f8a5e0f88750d2684e861035af8a0fe743e9abaeaa",
		2209, "4307777ca15abfaa8954dc20a5a3320dbac314644b3c73a528721c0feca0d8b6",
	},
	{
		"duc_tri",
		4864, "a7ca96c6852e5c54189e35712bef8874e6fa7db9ef40d2b35415e37a96ed1627",
		2204, "ae7ac1ce851c516ab7cbf1b2dcf6d1f217d845ad8d89e67f6884c8f4ae2b2ece",
	},
	{
		"kim_thanh",
		4587, "f8eaa7d25a67a804639d679e84d704474e6cd56128f35c542c17f9c44a58cc95",
		2209, "88fcba766014f1fccdc1fdd70410dafc39a873efdbb489fe31838e2f605598ff",
	},
	{
		"mai_anh",
		4635, "3821233d371217dbde7953d0a477bce826c2a536e69a4b64059a54b0fb5f3ab9",
		2212, "675f85a6cbd97efdf8fdc14cd42b81b519781926885a98e8e9eb8d5343488781",
	},
	{
		"manh_dung",
		3635, "5fd0ea71fe3ac0d1eff233324f603be920f50e88bcb9240e48c3040b8ed03b9a",
		2216, "6f80acfe4fff4eb53e5ce3a1f58f2d39303669250d1a8d621019d88679bec357",
	},
	{
		"minh_duc",
		3191, "2c1fec0bc3d151a71335b2ea465b2c57e0a902eabf2456456337f3fd596f9fa2",
		2214, "308923f826c1471cc3a8118968c520c5813ed5c9ef3401659a5d9d03e5335b4b",
	},
	{
		"minh_quan_pro",
		4348, "3e4e64aaaf657e68e906e16fdb7955e596f5b4ff94ef77dbd2313469312e5b2d",
		2206, "f7bdb7235f5e3c14f9a45e60da8700df9b05eb6f880adf1cc143458c3c12b281",
	},
	{
		"minh_triet",
		3559, "301649bbc47e2276392091055b42967928541453550013d4ada494284797c617",
		2209, "b9a5fbefa992a012f3fc8d898aebda5248aef9cd7984d1a28bd0cf273a882537",
	},
	{
		"my_duyen",
		4729, "2e60ac6335aebc9f948cbf8b905d9625f5ef9a268b45be41e8cb47e887d781a5",
		2215, "a4d6fb831600f6f819fb92e138000d59335bac644662747487a0e36811388a40",
	},
	{
		"ngoc_huyen",
		4019, "6798a6cb4ec607d1403ae249a711bda931eb8d3049bdec26f8a758be42a574e4",
		2218, "648be3a2c36191cf35c0234d7c2089aa64cdd2ff4714e5774f1d92b2399b5a9d",
	},
	{
		"ngoc_linh",
		3705, "14b7a39788e6c06196ff272123713f4d7a4684dd9439f609036481e1fd41acff",
		2207, "05615861f5f2a2486f27f5a496a411b70c237b67f60b3641051e0763057cc34e",
	},
	{
		"ngoc_tran",
		2869, "ec7356e9a9ec8976fe1b622acc596d07754a01e95a41f94ef7a3554432d7dd29",
		2204, "eb3c7956ffc73c9b9f67e507aedf35fd9562d7b8d0ba8caa347367139f06ff9c",
	},
	{
		"pham_tuyen",
		3957, "e08e6ade6d79f14f365b9d6b0f5e976e4c1eda0327b51e77c11423f250788865",
		2215, "ab1d8fb2de077d233327df815458c535e884408de13ad83ef0a5f860a6ba0b14",
	},
	{
		"quang_son",
		2738, "52b29d11b493dedf4502d3754b004bdda247e00e91997f24929d6609d3b2fece",
		2217, "e7b702c59974a5eae4a438ea03feedf5bb184b27f5b25b7e853f645cd127e28c",
	},
	{
		"quynh_anh",
		4460, "363b2eee93aeca4f789e1ce63ad904d7e0bef88bb20c830dd2e559ea3fe0054a",
		2211, "ab66bc624b0ffaa735c8ece1aa71b12f18b48bddc2e7cd27ba9eec3d85c2bce9",
	},
	{
		"thai_son",
		3117, "63aa0153fe57ce4e18500cef90fbb0dd80d74dd478627bde4294b4d91b31f94d",
		2209, "3349e8a1bda30f29ffbb7cb8f7c08c8408778e1739c9a0f3fc9bac4acf30e748",
	},
	{
		"thanh_binh",
		2655, "b43c63e1c703718dc62477fb32b752e0748e272d725dc3997855a864fd107f25",
		2226, "df8e0cdc1b6b438ea97771d79893a486ca80c01ea7fb1416610f8d16003e021d",
	},
	{
		"thien_tam_duc",
		6224, "3ecf6314ae2c75df07d69f0e3fa390620c6302caf4253dd38ac678bd063d5979",
		2215, "75eb3563bb0bd59ba867c81bfa4bd2ee1ceaa6ea562c9294e234f51e8a977b4e",
	},
	{
		"thuc_doan",
		2499, "9d084951e34f7c2d3cf7c6bb0f2fbcdc6e61e1e369bb0dfed1c2874077ca6bad",
		2205, "aae1818cda77c25d6ccd39c64387695b895fa5e85c7b279205fea744fb95a400",
	},
	{
		"thuy_dung",
		3460, "794a29bd068791315eb5855422135ed5e35fbe6c57f6fe257142b42633cb15aa",
		2206, "9bbb198a7eb0166913d0c3369729dc440ca010e118590fce01640ff3b70bb3ee",
	},
	{
		"truc_ly",
		3737, "8d4fc8795ae19bf23f86fa2ed26843ebb0d6ec14a6a4488a821d951766ee74e5",
		2211, "eb918bb627224ae35385cd129324c2e3bd393dfea9ffe0cf732bf5b8667bd433",
	},
	{
		"xuan_vinh",
		763, "0ac59a700170192d25caca083464d408efac0090febdf0ef81dffe9f1ef3d052",
		2221, "6894bdd8957297c9069e9ae1a0473518af20c91f4ea37d072332c62415e668bb",
	},
}
