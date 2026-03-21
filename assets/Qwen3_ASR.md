## Page 1

                                                                                  
                                                                                  
                                                                                  
                                                                  2026-01-29      
                                                                                  
                            Qwen3-ASR  Technical Report                           
                                                                                  
                                                                                  
                                     QwenTeam                                     
                          https://huggingface.co/collections/Qwen/qwen3-asr       
                          https://modelscope.cn/collections/Qwen/Qwen3-ASR        
                          https://github.com/QwenLM/Qwen3-ASR                     
                                                                                  
                                      Abstract                                    
                                                                                  
               Inthisreport,weintroduceQwen3-ASRfamily,whichincludestwopowerfulall-in-one
               speech recognition models and a novel non-autoregressive speech forced alignment
               model. Qwen3-ASR-1.7BandQwen3-ASR-0.6BareASRmodelsthatsupportlanguage
               identificationandASRfor52languagesanddialects. Bothofthemleveragelarge-scale
               speech training data and the strong audio understanding ability of their foundation
               modelQwen3-Omni. Weconductcomprehensiveinternalevaluationbesidestheopen-
               sourced benchmarks as ASR models might differ little on open-sourced benchmark
               scoresbutexhibitsignificantqualitydifferencesinreal-worldscenarios.Theexperiments
               revealthatthe1.7Bversionachievesstate-of-the-artperformanceamongopen-sourced
               ASR models and is competitive with the strongest proprietary APIs while the 0.6B
               version offers the best accuracy–efficiency trade-off. Qwen3-ASR-0.6B can achieve
               anaveragetime-to-first-tokenaslowas92msandtranscribe2,000secondsspeechin
               1 second at a concurrency of 128. Qwen3-ForcedAligner-0.6B is an LLM based NAR
               timestamppredictorthatisabletoaligntext-speechpairsin11languages. Timestamp
               accuracyexperimentsshowthattheproposedmodeloutperformsthethreestrongest
               force alignment models and takes more advantages in efficiency and versatility. To
               furtheracceleratethecommunityresearchofASRandaudiounderstanding,werelease
               thesemodelsundertheApache2.0license.                               
          1 Introduction                                                          
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          Figure1: Qwen3-ASRfamilyincludesall-in-oneASRmodelswithadvantagesinmultilingual,noisy
          speechrecognition,singingvoicerecognitionandinferenceefficiency,soastoanovelmultilingualspeech
          forcedalignmentmodelforpredictingtimestampsofwordsorsentencesinASRresults.
                                                                                  
          Inrecentyears,AutomaticSpeechRecognition(ASR)hastransitionedfromtraditionalend-to-end(E2E)
          paradigms, e.g., Transducer (Graves, 2012) and AED (Chan et al., 2016; Radford et al., 2023) to the
                                                                                  
                                         1                                        
                                                                                  
                                                                                  

## Page 2

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          LargeAudio-LanguageModel(LALM)paradigm. ComparedwithtraditionalASR,thisparadigmcan
          takeadvantageofthelanguagemodelingcapabilitiesandworldknowledgeoflargelanguagemodels.
          Themodelfirstformsahigh-levelunderstandingoftheaudiosignalandthengeneratestranscription
          conditionedonthisunderstanding,ratherthanrelyingsolelyonbottom-upacousticpatternmatching.
          Under this paradigm, issues that are relatively challenging for conventional ASR models—such as
          long-formtranscription,robustnesstonoise,world-knowledgeandnamed-entityrecognition,aswellas
          multilingualanddialectalcoverage,canbeaddressedmorenaturally.           
          Inreal-worlddeployments,ASRsystemsareoftenrequiredtooutputtimestampsalongsidetranscripts
          (e.g.,forsubtitlegeneration). Priorworktypicallyperformstimestampingasapost-processingstepusing
          techniquessuchasCTCorCIF(Kürzingeretal.,2020;Rastorguevaetal.,2023;Shietal.,2023). Wewould
          liketohighlightthatanLALM-basedapproachcanyieldmoreaccurateandfastertimestampprediction
          atarbitrarytemporalgranularities,andthat,byleveragingthemultilingualcapacityofLALMs,asingle
          unifiedmodelcanprovidetimestampalignmentacrossdiverselanguages.         
          In this report, we present the Qwen3-ASR family, including Qwen3-ASR-1.7B and Qwen3-ASR-0.6B -
          twoall-in-oneASRmodelswithlanguageidentification(LID)abilityfor52languagesanddialects,and
          Qwen3-ForcedAligner-0.6B - the first lightweight LALM-based multilingual forced aligner supporting
          11languagesandflexibletimestamppredictiongranularities. Thesemodelsareposttrainedfromthe
          strong foundation model of Qwen3-Omni (Xu et al., 2025a). For evaluating the performance of ASR
          modelsonbenchmarksoutoftheopen-sourcedones(ASRmodelsatpresenthavereachedthelimit
          ofannotationerrorsonseveraltestsets),webuildaseriesofinternalbenchmarkscoveringmorethan
          complex acoustic environment, dialects, elders and kids speech and multilingual. Qwen3-ASR-1.7B
          achieves state-of-the-art (SOTA) performance among open-sourced ASR models and is competitive
          withthestrongestproprietarycommercialAPIs. Qwen3-ASR-0.6Boffersthebestaccuracy-model-size
          trade-off, making it a strong choice for on-device deployment. Qwen3-ForcedAligner-0.6B delivers
          highlyaccurateforced-alignmenttimestampsandinheritsthekeycapabilitiesofQwen3-ASR,including
          multilingualandlong-formspeechsupport,enablingscalablelabelingofspeech-transcriptpairs.
          ThekeyfeaturesandcontributionsoftheproposedQwen3-ASRfamilymodelscanbesummarizedas:
             • Achievesstate-of-the-artall-in-oneASRandLIDperformance. Qwen3-ASR-1.7BandQwen3-
               ASR-0.6Bfinelysupport30languages,22ChinesedialectsASR,andEnglishfromcountriesand
               regionsworldwide. Thesetwomodelsalsoconductrobustspeechrecognitionundercomplex
               environment,includingbutnotlimitedtosingingvoiceandsongrecognition,noiseenvironment
               recognitionandcomplextextpatternsrecognition.                      
             • Presentsnovelspeechforcealignmentarchitecture. Tothebestofourknowledge,weintroduce
               thefirstLargeLanguageModelbasedspeechforcedalignerthatproducesaccuratetimestamps
               atflexiblegranularities,includingword,sentence,andparagraphlevels. Incontrasttoexisting
               toolssuchastheMontrealForcedAligner(MFA)andNeMoForcedAligner(NFA),ourmodel,
               Qwen3-ForcedAligner-0.6B,offersaunified,multilingualsolutionthataddressesthelackofan
               all-in-oneforcedalignmentsystemwithintheQwen3-ASRfamilyandfulfillsacriticalfunctional
               componentforcomprehensivespokenlanguageprocessing.                 
             • Open-sourcemodelsandacomprehensiveinferenceandfine-tuningframework. Inaddition
               toreleasingtheweightsofthreemodels,weprovideafullyopen-source,user-friendlycodebase
               that supports inference with multiple features (e.g., multi-granularity alignment, streaming
               transcription,andmultilingualprocessing)aswellasareproduciblefine-tuningrecipe. Wehope
               this unified toolkit will accelerate research and development efforts in the automatic speech
               recognitioncommunity.                                              
          2 Qwen3-ASR                                                             
          2.1 Architecture                                                        
          Qwen3-ASR family models leverage Qwen3-Omni as a foundation model, which proved to obtain
          strongaudiounderstandingability(Xuetal.,2025b). SpeechtorecognizeisfirstfedtoAuTencoder,
          whichispretrainedseparatelyfromQwen3-OmniandQwen3-ASR.AsillustratedinFigure2(left),AuT
          is an attention-encoder-decoder (AED) based ASR model which conducts 8 times downsampling to
          Fbank feature with 128 dimensions, yielding a 12.5Hz token rate audio encoder. We use a dynamic
          flashattentionwindowsizerangingfrom1sto8s,whichallowsQwen3-ASRtoperformbothstreaming
          inference with short chunks and offline inference with long queries. The architecture of models we
          are releasing is illustrated as Figure 2(right) and detailed as below: Qwen3-ASR-1.7B is built with
          Qwen3-1.7B,aprojector,andanAuTencoderwith300Mparametersand1024hiddensize. Thismodel
          demonstratesstrongperformanceinmultilingualanddialectspeechrecognition,soaswellasrobustness
                                         2                                        

## Page 3

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
             Hi, I’m Qwen, your helpful assistant. <eos> Language Chinese<asr_text>Hi, I’m Qwen, your helpful assistant.
                                                                     ...          
             AuT Decoder                                                          
                 Decoder Cross-Attention                                          
             8×                                   Qwen3 LM                        
                  Decoder Self-Attention                                          
          AuT Hidden, 12.5Hz ... Qwen Tokenizer ...                  ...          
                                                   z                              
             AuT Encoder                                                          
              32× Self-Attention Layer Qwen   Pretrained AuTEncoder Qwen          
                                    Tokenizer                 Tokenizer           
              3×  Downsampling Conv2d                                             
           FBank, 100Hz              Entities               Language Chinese<asr_text>
                                     TongyiLab,            Hi, I’m Qwen, your helpful assistant.
                                     Qwen,                                        
                                     Q Q w w e e n n -O A m SR n , i, Hi, I’m Qwen, your helpful assistant.
              <sos> Hi, I’m Qwen, your helpful assistant. …                       
                  Figure2: ArchitectureofAuT(left)andtheoverviewofQwen3-ASR(right).
          undercomplexacousticenvironmentandtextpatterns. Qwen3-ASR-0.6BisbuiltwithQwen3-0.6B,a
          projectorandanAuTencoderwith180Mparametersandahiddensizeof896. Wedesignthiscompact
          model to balance recognition accuracy and inference efficiency, while remaining highly competitive
          amongsub-1B-parameterASRmodels.                                         
          2.2 TrainingStrategies                                                  
          ThetrainingprocessofQwen3-ASRconsistsofAuTpretraining,Omnipretraining,andASRpost-training,
          wherethefirsttwostagesareidenticaltothoseofQwen3-Omni.                  
            (1) AuTpretraining. Inthisstage,weaimtoobtainapretrainedencoderundertheAEDframework
               usinglarge-scalelabeleddata. Weleverageapproximately40millionhoursofpseudo-labeled
               ASRdata,wherethemajorityisinChineseandEnglish. Thispretrainedencoderisshownto
               providegeneralandstableaudiorepresentationsunderdynamicattentionwindowsizes.
            (2) Omni pretraining. We use the pretrained Qwen3-Omni model as the foundation model for
               ASRtraining. Omnipretrainingisconductedonmulti-taskaudio,vision,andtextdata. Inthis
               stage,bothQwen3-ASR-0.6BandQwen3-ASR-1.7Baretrainedwith3trilliontokens,acquiring
               multi-modalunderstandingcapability. Thedetailedtrainingpipelinefollows(Xuetal.,2025b).
            (3) ASR supervised finetuning (SFT). In the SFT stage, we perform style transfer on the ASR
               input/outputformatwithasubstantiallysmallersetofmultilingualdatathatisdisjointfromthe
               pretrainingcorpus. BesidesstandardChinese,EnglishandmultilingualASRdata,SFTstagealso
               utilizesnon-speechdata,streaming-enhancementdataandcontextbiasingdata. Specifically,we
               trainthemodeltobeanASR-onlymodelthatdoesnotfollownatural-languageinstructionsinthe
               prompt,inordertomitigateinstructioninjectionandinstruction-followingfailures. Theoutput
               ofQwen3-ASRhasoutputsintwotypesforthegivenaudio, withandwithoutrecognizable
               humanspeech:                                                       
                 Qwen3-ASR output style                                           
                 Outputstyle1:Forrecognizablespeech                               
                <|im_start|>assistant                                             
                 languageEnglish<asr_text>TodaywereleasemodelsincludingQwen3-ASR-1.7B.<|im_end|>
                 Outputstyle2:Fornospeechdetected                                 
                <|im_start|>assistant                                             
                 languageNone<asr_text><|im_end|>                                 
               Meanwhile, the model learns to utilize the context tokens inside the system prompt as back-
               groundknowledge,allowinguserstoobtaincustomizedASRresults.         
            (4) ASRreinforcementlearning(RL).Atthelaststage,weuseGroupSequencePolicyOptimiza-
               tion(GSPO, Zhengetal.(2025))forfurtherimprovingthequalityofrecognition. Itturnsout
               thatRLplaysanessentialroleinmodels’noiserobustness,transcriptionstabilityandabilityto
               analyzedifficultcases. ThetotaldataleveragedbyRLstageisabout50kutterancesincluding
               35%ChineseandEnglishdata,35%multilingualdataand30%functionaldata,whichaimsat
               improvingtranscribingstabilityincomplexenvironments.               
                                         3                                        
                                                                                  

### Table 1 (Page 3)

|  |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |


## Page 4

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          2.3 Features                                                            
          Withthearchitectureandtrainingstrategiesintroducedabove,Qwen3-ASRfamilymodelsarenotablein
          theaspectsbelow:                                                        
                                                                                  
          Table1: FeaturesoftheQwen3-ASRmodelfamily. Qwen3-ASR-1.7BandQwen3-ASR-0.6Bsupport52
          languagesanddialects,comprising30languagesand22Chinesedialects. Qwen3-ForcedAligner-0.6B
          supports11languages. Seq. Len. denotesthemaximumaudiolengthforsingleinferenceinseconds,
          andNARdenotesnon-autoregressiveinference.                               
                                                    Inference                     
             Model  SupportedLanguages SupportedDialects   Seq.Len. AudioTypes    
                                                     Mode                         
                    Chinese(zh),English(en),                                      
                    Cantonese(yue),Arabic(ar),                                    
                    German(de),French(fr), Anhui,Dongbei,Fujian,Gansu,            
                    Spanish(es),Portuguese(pt), Guizhou,Hebei,Henan,Hubei,        
                    Indonesian(id),Italian(it), Hunan,Jiangxi,Ningxia,            
                    Korean(ko),Russian(ru), Shandong,Shaanxi,Shanxi,              
                    Thai(th),Vietnamese(vi), Sichuan,Tianjin,Yunnan,Zhejiang.     
           Qwen3-ASR-1.7B& Japanese(ja),Turkish(tr), Cantonese(HongKongaccent), Offline/ Speech,
           Qwen3-ASR-0.6B Hindi(hi),Malay(ms), Cantonese(Guangdongaccent), Streaming 1200s SingingVoice,
                    Dutch(nl),Swedish(sv), Wulanguage,Minnanlanguage. SongswithBGM
                    Danish(da),Finnish(fi),                                       
                    Polish(pl),Czech(cs),                                         
                    Filipino(fil),Persian(fa),                                    
                    Greek(el),Hungarian(hu),                                      
                    Macedonian(mk),Romanian(ro)                                   
                    Chinese,English,Cantonese,                                    
                    French,German,Italian,                                        
             Qwen3-                                                               
                    Japanese,Korean,Portuguese, –    NAR    300s   Speech         
           ForcedAligner-0.6B                                                     
                    Russian,Spanish                                               
            (1) AccurateChineseandEnglishASR.ChineseandEnglishaccountforthemajorityofthetrain-
               ing data across all stages, and the model achieves leading Chinese and English recognition
               performanceovermultiplebenchmarkscomparedwithmanycompetingsystems. 
            (2) Multilingual,multipledialectssupporting. Qwen3-ASR-1.7BandQwen3-ASR-0.6Bsupport30
               languagesand22dialects,detailedinTable1.                           
            (3) Long-formandstreaminginference. Qwen3-ASR-1.7BandQwen3-ASR-0.6Bnaturallysupport
               singlespeechnolongerthan20minutesandstreaming/offlineunifiedinference.
            (4) Singingvoiceandsongsrecognition. Qwen3-ASR-1.7BandQwen3-ASR-0.6Brecognizesinging
               voiceandsongsaccurately. Inadditiontoachievingstrongsinging-voicerecognition,theQwen3-
               ASRfamilyalsosupportsdirecttranscriptionofcompletesongswithbackgroundmusic(BGM),
               demonstratingrobustnesstoaccompanimentandcomplexmusicalmixtures.   
          2.4 InferenceEfficiency                                                 
          ThespeedbenchmarksofQwen3-ASRareconductedintwosettings: offlinebatchinferenceandonline
          asynchronousinference. TheformerisevaluatedusingvLLM’sofflinebatchgeneration,whilethelatter
          isevaluatedwithamulti-concurrencyrequestsetupbasedonvLLMServe,whichbetterreflectsinference
          efficiencyinindustrialenvironments. AllexperimentsarerunwithvLLMv0.14.0,withCUDAGraph
          enabledandbfloat16precisionforinference. TheresultsinTable2showthat,underdifferentconcurrency
          levels,Qwen3-ASR-0.6BcanachieveanaverageTime-to-First-Token(TTFT)aslowas92ms. Itreaches
          areal-timefactor(RTF)aslowas0.064andthroughputashighas2000ataconcurrencyof128,which
          meansitcanprocess2,000secondsofaudiopersecond.                          
          3 Qwen3-ForcedAligner                                                   
          3.1 Overview                                                            
          Qwen3-ForcedAligner-0.6Baimstoestimatethestartandendtimestampsofeachwordorcharacterina
          speech,giventhecorrespondingtranscript. Qwen3-ForcedAligner-0.6Breframestheforcedalignment
          task within a slot-filling formulation. Specifically, given a speech and a transcript augmented with
          specialtokens[time]thatdenoteword-levelorcharacter-levelstartandendtimestampslots,Qwen3-
          ForcedAligner-0.6Bdirectlypredictsthecorrespondingdiscretetimestampindicesforeachslot.
          ThekeyfeaturesandcontributionsofQwen3-ForcedAligner-0.6Bcanbesummarizedas:
                                         4                                        

## Page 5

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          Table 2: Efficiency of Qwen3-ASR family models. Qwen3-ASR-0.6B and Qwen3-ASR-1.7B sup-
          port vLLM-based inference in both offline batch and online asynchronous mode, while Qwen3-
          ForcedAligner-0.6BsupportsofflinebatchinferenceinPyTorchonly. Allmeasurementsinthetable
          arebasedoninputaudioofapproximately2minutesforASRand1minuteforFAinlength,andall
          inferenceisperformedonasingletypicalcomputingresource. Conc. denotestheconcurrencylevel.
          TTFTp95denotesthe95thpercentileTTFTlatency.                             
                                                                                  
                                  Offline            Onlineasync                  
          Model                                                                   
                          Conc. RTF Throughput TTFTavg.(ms) TTFTp95(ms) RTF Throughput
                           1  0.00923 108.34  92      105   0.00940 106.38        
                           2  0.01124 177.94 103      168   0.01108 180.51        
                           4  0.01284 311.53 132      203   0.01224 326.80        
                           8  0.01600 500.00 228      417   0.01472 543.48        
                           16 0.02384 671.14 459      882   0.01936 826.45        
          Qwen3-ASR-0.6B                                                          
                           32 0.03808 840.34 820      1575  0.02912 1098.90       
                           64 0.06336 1010.10 1631    3196  0.04352 1470.59       
                          128 0.11264 1136.36 3210    6195  0.06400 2000.00       
                          256 0.21504 1190.48 -        -      -     -             
                          512 0.44544 1149.43 -        -      -     -             
                           1  0.01482 67.48  102      113   0.01483 67.43         
                           2  0.01540 129.87 117      170   0.01530 130.72        
                           4  0.01712 233.64 135      192   0.01688 236.97        
                           8  0.02072 386.10 224      382   0.02000 400.00        
                           16 0.02896 552.49 443      791   0.02640 606.06        
          Qwen3-ASR-1.7B                                                          
                           32 0.04608 694.44 847      1570  0.03968 806.45        
                           64 0.07360 869.57 1597     2942  0.06208 1030.93       
                          128 0.13056 980.39 3392     6227  0.10496 1219.51       
                          256 0.24320 1052.63 -        -      -     -             
                          512 0.50176 1020.41 -        -      -     -             
                           1  0.00889 112.49  -        -      -     -             
                           2  0.00232 862.07  -        -      -     -             
                           4  0.00432 925.93  -        -      -     -             
                           8  0.00832 961.54  -        -      -     -             
          Qwen3-ForcedAligner-0.6B                                                
                           16 0.01696 943.40  -        -      -     -             
                           32 0.03584 892.86  -        -      -     -             
                           64 0.08192 781.25  -        -      -     -             
                          128 0.19712 649.35  -        -      -     -             
             • AccurateTimestampPrediction. Qwen3-ForcedAligner-0.6Bexhibitssubstantiallylowertimes-
               tamppredictionshifts,achievingarelativereductionof67%~77%inaccumulatedaverageshift
               onthehuman-labeledtestdatasetscomparedwithotherforcedalignmentmethods.
             • BroadApplicationScenarios. Qwen3-ForcedAligner-0.6Bsupportsspeechin11languageswith
               durationsofupto300seconds,includingcross-lingualscenarios,andallowsuserstoflexibly
               customizetimestamppredictionforanywordorcharacter.                 
             • FastInferenceSpeed. Qwen3-ForcedAligner-0.6Babandonsthenext-tokenpredictionparadigm
               andadoptsnon-autoregressive(NAR)inferencefortimestampprediction.   
          3.2 ModelDesign                                                         
          AsshowninFigure3,Qwen3-ForcedAligner-0.6BemploysapretrainedAuTencodertoprocesstheinput
          speechsignalandobtainspeechembeddings. Thetranscriptisreformattedbyappendingstartandend
          timestamplabelstoeachwordorcharacter,afterwhicheachtimestamplabelisreplacedwithaspecial
          token[time]andfedintothetokenizer. Moreover,thetimestamplabelsinthetranscriptarediscretized
          intoindicesbydividingeachtimestampvaluebythe80msframedurationoftheAuTencoderoutput.
          SpeechandtextembeddingsequencesareprocessedbytheQwen3-0.6BLLM,followedbyatimestamp
          predictionlinearlayerthatpredictstimestampindicesfortheentireinputsequence. Inthiswork,the
          maximumnumberofclassesis3,750,correspondingtosupportforspeechinputsofupto300s.
          TheAuTencoderandthemultilingualQwen3-0.6BLLMjointlyprovideQwen3-ForcedAligner-0.6Bwith
          multilingualandcross-lingualcapabilities. Specifically, theAuTencoder, pretrainedonalarge-scale
          multilingualcorpus,generateseffectiveframe-levelspeechembeddingsformultiplelanguages,while
          themultilingualQwen3-0.6BLLMhandlessemanticinformationacrossdifferentlanguages. Inaddition,
          thespecialtoken[time]andthetimestamppredictionlayerdonotrelyonlanguage-specificphoneme
          setsordictionaries. DetailscanbefoundinMuetal.(2026b).                  
                                         5                                        

## Page 6

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          Figure 3: Illustration of Qwen3-ForcedAligner-0.6B. During training, randomly masked timestamp
          slots are dynamically inserted into the token sequence to represent word or character boundaries.
          The combined sequence is fed into Qwen3-0.6B LLM, and a timestamp prediction layer predicts the
          corresponding timestamp indices for each slot. Supervision is applied with cross-entropy loss on
          synchronouslyalignedlabelandoutputsequences.                            
                                                                                  
          3.3 TrainingStrategies                                                  
          TrainingQwen3-ForcedAligner-0.6Brequiresword-levelorcharacter-leveltimestamplabelsforalarge
          numberofspeech–transcriptpairs. However,becausemanualannotationisprohibitivelyexpensive,we
          usepseudo-timestamplabelsgeneratedbytheMontrealforcedaligner(MFA)McAuliffeetal.(2017),
          whichisamongthemostaccurateexistingforcedalignmentmethods. ItisimportanttonotethatMFA
          pseudo-labelsinherentlycontainnoiseandsystematicshifts. Qwen3-ForcedAlignerdoesnotsimply
          replicate MFA outputs; instead, it distills and smooths these pseudo-labels, resulting in more stable
          timestamppredictionswithreducedshift.                                   
          LALMs typically use a training scheme in which the last token of the output sequence and the first
          token of the label sequence are removed, creating a one-position offset between the two sequences;
          the cross-entropy loss is then computed to implement the standard next-token prediction paradigm.
          However,thisparadigmisnotsuitableforfillingtimestampslots. Qwen3-ForcedAligner-0.6Bemploys
          causaltraining,keepingtheoutputandlabelsequencesnon-shifted,whichallowsthemodeltoexplicitly
          recognize timestamp slots during training and predict the timestamp indices to fill them. Moreover,
          causaltrainingenablesQwen3-ForcedAligner-0.6Btoincorporatepriorcontextualinformationwhen
          predictingthetimestampforthecurrentslot,ensuringglobalconsistencyintimestampprediction. The
          cross-entropylossiscomputedonlyinthetimestampslots,therebyfocusingthetrainingobjectiveof
          Qwen3-ForcedAligner-0.6Bontimestampslotfilling.                         
          Inaddition,Qwen3-ForcedAligner-0.6Bemploysadynamicslotinsertionstrategyduringtrainingto
          enhanceitsgeneralizationcapability. Specifically, foreachwordorcharacterinasample, themodel
          randomlydetermineswhethertoinsertstartandendtimestampslotsafterward.    
          3.4 InferenceandUsability                                               
          Sincethetokensequencesremainnon-shiftedduringtraining,userscaninsertstartandendtimestamp
          slotsafteranywordorcharacter,andQwen3-ForcedAligner-0.6Busesnon-autoregressive(NAR)decod-
          ingtopredictthetimestampindicesforallslotsinthetranscriptsimultaneously. Oncethetimestamp
          indicesareobtained,multiplyingeachindexby80msrecoverstheactualpredictedtimestamps.
          ThespeedbenchmarkforQwen3-ForcedAlignerisconductedwithFlashAttentionandbfloat16. Sincethe
          modelisnon-autoregressive,theinferencespeeddifferencebetweenTransformersandvLLMisrelatively
          small; therefore, allourbenchmarksarerunwithTransformers. TheresultsinTable2showthatthe
          modelcanmaintainanRTFcloseto0.001evenunderhighconcurrency,i.e.,itcanprocess1,000seconds
          ofaudiopersecond.                                                       
                                                                                  
                                         6                                        
                                                                                  
                                                                                  

## Page 7

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          4 Experiments                                                           
          4.1 EvaluationDetails                                                   
                                                                                  
          Baseline Systems. To validate the Qwen3-ASR family, we conduct comparative evaluations against
          state-of-the-art(SOTA)closed-sourceASRAPIsandwidelyusedopen-sourcemodels. Specifically,we
          compareQwen3-ASRwiththreeleadingproprietaryservices:GPT-4o-Transcribe(OpenAI,2024),Gemini-
          2.5-Pro(Comanicietal.,2025),andDoubao-ASR(Baietal.,2024). Wefurtherincludeseveralmultilingual
          open-sourcebaselines,namelyWhisper-large-v3(Radfordetal.,2023),FunASR-MLT-Nano(Anetal.,
          2025),andGLM-ASR-Nano(Z.ai,2025). Together,thesebaselinesrepresentstrongcommercialsystems
          andcompetitiveopen-sourcealternatives,enablingacomprehensiveevaluationofQwen3-ASRunder
          representativereal-worldconditions.                                     
          BenchmarkIntroduction. Weadoptafour-partevaluationprotocoltomeasurethespeechrecognition
          performanceoftheproposedQwen3-ASRseries:                                
          1. Publicbenchmarks(EnglishandChinese). Weevaluateabroadsetofpublicbenchmarks(Conneau
           etal.,2023;Ardilaetal.,2020;Zhangetal.,2022;Panayotovetal.,2015;Daietal.,2025;Lietal.,2025)
           and report the results separately for subsets of English, standard Mandarin and Chinese dialects,
           includingtworecentlyreleasedbenchmarks.                                
          2. Internalrobustnesssuite. Westress-testthemodelunderchallengingreal-worldconditionsusinga
           comprehensivein-housesuite,coveringEnglishspeechfrommultiplecountriesandaccents(16accent
           groupsintotal),22Chinesedialectvarieties,anddifficultscenariosincludingelderlyandchildren’s
           speech,extremelylowsignal-to-noise(SNR)ratios,nonfluentandtongue-twister-likerepetitivespeech,
           andmulti-speakerChineseconversationalspeech. Thesesettingsenableasystematicassessmentof
           robustnesstoaccent/dialectvariabilityandcomplexacousticandlinguisticconditions.
          3. Multilingualevaluation. ThemodelsupportsASRfor30languages. WeevaluateonCommonVoice,
           Fleurs,MLS,MLC-SLM(Muetal.,2026a),andaninternallycuratedtestsetspanning15languages.
           ThelanguageinventoryofeachbenchmarkisspecifiedinSection2.3. SinceFleurscoversaparticularly
           largeanddiversesetoflanguages,weadditionallyreportresultsonprogressivelyexpandedlanguage
           subsetsgroupedbylanguagepopularityandpracticalusageforamorefine-grainedcharacterization.
           Meaningwhile,weevaluatethelanguageidentificationperformanceonthemultilingualopen-source
           benchmarks.                                                            
          4. Singingvoicerecognition. Weevaluatesingingvoicetranscriptiononbothpublicbenchmarksand
           aninternaltestset. Intheinternalevaluation,weemphasizelong-formtranscriptionwhereanentire
           songisprovidedasasingleinput,toassessrobustnesstolong-durationaudioaswellasthedistinctive
           acousticandrhythmicpropertiesofsinging.                                
          EvaluationMetrics. Forrecognitionaccuracy,wereporteitherworderrorrate(WER)orcharactererror
          rate (CER) depending on the language. We use CER for character-based languages (e.g., Mandarin
          Chinese,Cantonese,andKorean)andWERforword-delimitedlanguages(e.g.,English,German,and
          French). Whenaggregatedresultsareneeded(e.g.,averageperformanceacrossmultiplelanguagesor
          dialects),wereportthemacro-average(i.e.,theunweightedmeanacrosslanguages/dialects). Thebest
          resultineachtableishighlightedinbold. Inaddition,whenQwen3-ASR-0.6Bisthebest-performing
          modelafterexcludingthelargerQwen3-ASR-1.7B,wealsohighlightitinbold.     
          Forlanguageidentification,wereportlanguageidentificationaccuracy.       
          Fortimestampaccuracy,Qwen3-ForcedAlignerusesAccumulatedAverageShift(AASShietal.(2023)),
          wherelowervaluesindicatemoreaccuratetimestamppredictions. AASisdefinedasthemeanabsolute
          difference between predicted timestamps and reference timestamps over all timestamp slots in the
          evaluateddatasets:                                                      
                                       1 ∑ N                                      
                                  AAS=     |nˆ −n |,                   (1)        
                                            i  i                                  
                                       N                                          
                                         i=1                                      
          whereNisthetotalnumberoftimestampslots,nˆ denotesthetimestamppredictedbyQwen3-ForcedAligner
                                       i                                          
          forsloti,andn isthecorrespondingreferencetimestampobtainedfromMontrealForcedAligner(MFA)
                   i                                                              
          ormanualannotations.                                                    
          4.2 English&ChineseASRPerformance                                       
          4.2.1 OpensourceASRBenchmarks                                           
          AsshowninTable3,Qwen3-ASRdeliversconsistentlystrongperformanceacrossEnglish,Mandarin
          Chinese, and multiple Chinese dialect benchmarks. It is competitive with leading commercial APIs
                                         7                                        

## Page 8

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          whilesubstantiallyoutperformingwidelyusedopen-sourcebaselines. ScalingfromQwen3-ASR-0.6B
          to Qwen3-ASR-1.7B yields clear and stable gains, indicating that the model benefits effectively from
          increasedcapacity.                                                      
          OnEnglishbenchmarks,Qwen3-ASRperformsparticularlywellondiverse,real-worlddata(e.g.,crowd-
          sourced or web-collected speech), where distribution shift is more pronounced than in read-speech
          settings. Inthesecases,Qwen3-ASR-1.7Bachievesthestrongestoverallresultsonseveraldatasets,while
          remainingclosetothebest-performingsystemsonstandardacademicevaluationssuchasLibriSpeech.
          ComparedwithcommercialAPIs,whoseperformancecanvarysubstantiallyacrossdatasets,Qwen3-ASR
          showsmoreconsistentaccuracyacrossabroadrangeofEnglishconditions.        
          OnMandarinChinese,Qwen3-ASRdemonstratesaclearadvantage. Itdeliversthebestoverallperfor-
          manceonmostMandarinbenchmarksinthetableandremainsreliableonmorechallenginglarge-scale
          evaluations. Notably,onWenetSpeech,whichcontainsdiverseacousticenvironmentsandmeeting-style
          speech,Qwen3-ASRoutperformstheavailablebaselinesbyalargemargin.         
          OnChinesedialectbenchmarks,Qwen3-ASRmaintainsstrongaccuracyundersubstantialpronunciation
          andlexicalvariation. ItconsistentlyranksamongthetopsystemsacrossCantoneseandotherdialect
          datasets,andperformsparticularlywellonmorechallenginglong-utterancesettings,demonstrating
          robustness beyond short, clean test conditions. While a small number of dialect-specific cases favor
          specializedcommercialAPIs,Qwen3-ASRremainshighlycompetitiveoverallandprovidesastrong
          general-purposesolutionacrossdialectswithoutper-dialectcustomization.   
          Overall,Table3highlightsthreekeyadvantagesofQwen3-ASR:(i)strongcross-domaingeneralization
          onEnglishbenchmarksbeyondcuratedreadspeech,(ii)state-of-the-artaccuracyonMandarinChinese
          acrossmultiplepublicdatasetsincludinglarge-scale,noisymeeting-stylespeech,and(iii)robusthandling
          ofChinesedialects,withespeciallystrongperformanceonCantoneseandlong/shortdialectalspeech.
          ThesefindingsdemonstratethatQwen3-ASRdeliversstrong,reproducibleperformanceacrossdiverse
          publicbenchmarks,whilealsoremainingcompetitivewithtop-tierclosed-sourceAPIs.
          Table3: EvaluationonEnglish,MandarinChinese,andarangeofChinesedialectbenchmarks. For
          thecommercialAPIsandtheopen-sourceWhisper-large-v3model,weobtainedresultsbyrunning
          inferenceonthetestsetsourselvesduetotheabsenceofpublishednumbers;forFunASR-MLT-Nano,
          wereporttheresultsfromitsofficialtechnicalreport. "N/A"denotesthatwecannotgetareasonable
          resultbytheofficialAPI."–"indicatesthatthecorrespondingbenchmarkresultisnotreported.
                       GPT-4o Gemini-2.5     Whisper Fun-ASR Qwen3-ASR Qwen3-ASR  
                                    Doubao-ASR                                    
                      -Transcribe -Pro       -large-v3 -MLT-Nano -0.6B -1.7B      
          English(en)                                                             
           LibriSpeech                                                            
                       1.39|3.75 2.89|3.56 2.78|5.70 1.51|3.97 1.68|4.03 2.11|4.55 1.63|3.38
           clean|other                                                            
           GigaSpeech   25.50  9.37   9.55    9.76    -     8.88    8.45          
           CV-en        9.08   14.49  13.78   9.90   9.90   9.92    7.39          
           Fleurs-en    2.40   2.94   6.31    4.08   5.49   4.39    3.35          
           MLS-en       5.12   3.68   7.09    4.87    -     6.00    4.58          
           Tedlium      7.69   6.15   4.91    6.84    -     3.85    4.50          
           VoxPopuli    10.29  11.36  12.12   12.05   -     9.96    9.15          
          Chinese(zh)                                                             
           WenetSpeech                                                            
                      15.30|32.27 14.43|13.47 N/A 9.86|19.11 6.35|- 5.97|6.88 4.97|5.88
           net|meeting                                                            
           AISHELL-2-test 4.24 11.62  2.85    5.06    -     3.15    2.71          
           SpeechIO     12.86  5.30   2.93    7.56    -     3.44    2.88          
           Fleurs-zh    2.44   2.71   2.69    4.09   3.51   2.88    2.41          
           CV-zh        6.32   7.70   5.95    12.91  6.20   6.89    5.35          
          ChineseDialect                                                          
           KeSpeech     26.87  24.71  5.27    28.79   -     7.08    5.10          
           Fleurs-yue   4.98   9.43   4.98    9.18    -     5.79    3.98          
           CV-yue       11.36  18.76  13.20   16.23   -     9.50    7.57          
           CV-zh-tw     6.32   7.31   4.06    7.84    -     5.59    3.77          
           WenetSpeech-Yue                                                        
                      15.62|25.29 25.19|11.23 9.74|11.40 32.26|46.64 -|- 7.54|9.92 5.82|8.85
           short|long                                                             
           WenetSpeech-Chuan                                                      
                      34.81|53.98 43.79|67.30 11.40|20.20 14.35|26.80 -|- 13.92|24.45 11.99|21.63
           easy|hard                                                              
          4.2.2 InternalASRBenchmarks                                             
          Tofurtherassessrobustnessinrealisticdeploymentsettings,weevaluateQwen3-ASRonourinternal
          robustnesssuite;resultsaresummarizedinTable4.Qwen3-ASRdeliversconsistentlystrongperformance
          acrossallsubsets,andscalingfrom0.6Bto1.7Byieldsstablegains. Intheaccented-Englishevaluation,
                                         8                                        

## Page 9

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          Table4: EvaluationoninternalEnglishandChinesetestsetscoveringmultipleaccentsanddialects,as
          wellaschallengingacousticconditionsanddifficultspeakingscenarios.       
                                                                                  
                         GPT-4o Gemini-2.5    Whisper Fun-ASR Qwen3-ASR Qwen3-ASR 
                                      Doubao-ASR                                  
                        -Transcribe -Pro      -large-v3 -MLT-Nano -0.6B -1.7B     
          AccentedEnglish                                                         
           Dialog-AccentedEnglish 28.56 23.85 20.41 21.30 19.96 16.62 16.07       
          ChineseMandarin                                                         
           Elders&Kids    14.27  36.93  4.17   10.61 4.54    4.48   3.81          
           ExtremeNoise   36.11  29.06  17.04  63.17 36.55   17.88  16.17         
           TongueTwister  20.87  4.97   3.47   16.63 9.02    4.06   2.44          
           Dialog-Mandarin 20.73 12.50  6.61   14.01 7.32    7.06   6.54          
          ChineseDialect                                                          
           Dialog-Cantonese 16.05 14.98 7.56   31.04 5.85    4.80   4.12          
           Dialog-ChineseDialects 45.37 47.70 19.85 44.55 19.41 18.24 15.94       
          Dialectcoverage:ResultsforDialog-AccentedEnglishareaveragedover16accents,andresultsforDialog-Chinese
          Dialectsareaveragedover22Chinesedialects.DetailedcategorydefinitionsareprovidedinSection2.3.
          Qwen3-ASRachievesthelowestWERamongallcomparedsystems,surpassingbothcommercialAPIs
          andopen-sourcebaselines,indicatingbettergeneralizationtoaccentvariation. OnMandarin,Qwen3-
          ASR-1.7Bperformsbestacrossallevaluatedsubsets,demonstratingrobustnessunderdifficultacoustic
          and speaking conditions. In dialectal Chinese, Qwen3-ASR again achieves the best results on both
          conversationalCantoneseandtheaggregated22-dialectevaluation;thegainsareparticularlypronounced
          inthemulti-dialectmixture,highlightingimprovedrobustnessaslinguisticdiversityincreases. Overall,
          theseinternalresultsareconsistentwiththepublic-benchmarkfindingsandfurtherconfirmthatQwen3-
          ASRprovidesreliablerecognitionqualityinhigh-variabilityscenarios.       
          4.3 MultilingualASRandLanguageIdentification                            
          4.3.1 MultilingualASRPerformance                                        
           Table5: EvaluationofmultilingualASRsystemsonacomprehensivesetofbenchmarkdatasets.
                             GLM-ASR Whisper Fun-ASR Qwen3-ASR Qwen3-ASR          
                            -Nano-2512 -large-v3 -MLT-Nano -0.6B -1.7B            
               Open-sourcedBenchmarks                                             
                MLS           13.32   8.62   28.70    13.19    8.55               
                CommonVoice   19.40   10.77  17.25    12.75    9.18               
                MLC-SLM       34.93   15.68  29.94    15.84    12.74              
                Fleurs        16.08   5.27   10.03    7.57     4.90               
                Fleurs†       20.05   6.85   31.89    10.37    6.62               
                Fleurs††      24.83   8.16   47.84    21.80    12.60              
               Qwen-ASRInternalBenchmarks                                         
                News-Multilingual 49.40 14.80 65.07   17.39    12.80              
            Languagecoverage:MLSincludes8languages:{da,de,en,es,fr,it,pl,pt}.     
            CommonVoiceincludes13languages:{en,zh,yue,zh_TW,ar,de,es,fr,it,ja,ko,pt,ru}.
            MLC-SLMincludes11languages:{en,fr,de,it,pt,es,ja,ko,ru,th,vi}.        
            Fleursincludes12languages:{en,zh,yue,ar,de,es,fr,it,ja,ko,pt,ru}.     
            Fleurs†includes8additionallanguagesbeyondFleurs:{hi,id,ms,nl,pl,th,tr,vi}.
            Fleurs††includes10additionallanguagesbeyondFleurs†:{cs,da,el,fa,fi,fil,hu,mk,ro,sv}.
            News-Multilingualincludes15languages:{ar,de,es,fr,hi,id,it,ja,ko,nl,pl,pt,ru,th,vi}.
          Inthispart,weillustratethemultilingualASRperformanceoftheQwen3-ASRseriesonabroadsetof
          publicbenchmarksaswellasourinternalmultilingualnewsevaluation(Table5). Overall,Qwen3-ASR-
          1.7Bachievesthebestaverageperformanceonmosttestsettings,showingstronggeneralizationacross
          languagesanddomains,whileQwen3-ASR-0.6Bprovidesacompetitivelightweightalternative.
          OnMLS,CommonVoiceandMLC-SLMbenchmarks,Qwen3-ASR-1.7Bconsistentlyoutperformsthe
          evaluatedopen-sourcebaselines, includingthewidelyusedWhisper-large-v3, andsubstantiallysur-
          passes smaller multilingual models. For Fleurs, which spans more languages and diverse recording
          conditions,Qwen3-ASR-1.7Bachievesthebestperformanceonthe12-and20-languagesubsets. How-
          ever,relativetoWhisper-large-v3,itsperformancedegradesonthefull30-languagesetting,indicating
          roomforimprovementinhandlingincreasedlinguisticdiversityandlong-taillanguages. Nevertheless,
                                         9                                        
                                                                                  

## Page 10

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          Qwen3-ASR-1.7Bremainsmarkedlybetterthanthe0.6Bvariant,suggestingthatmodelscalingimproves
          robustnessinmorechallengingmultilingualregimes.                         
          Finally, on our internal News-Multilingual benchmark, Qwen3-ASR-1.7B achieves the best overall
          performance,demonstratingstrongerrobustnesstodomainshift(e.g.,broadcast/news-stylespeech)than
          allbaselines. Overall,theseresultsindicateeffectivescalingbehaviorandstrongmultilingualrecognition
          acrossbothpublicandinternalevaluations. Per-languageresultsfortheQwen3-ASRfamilyareprovided
          intheAppendix.                                                          
          4.3.2 LanguageIdentificationPerformance                                 
                                                                                  
               Table6: Languageidentificationaccuracy(%)↑onopen-sourcemultilingualtestsets.
                            Whisper-large-v3 Qwen3-ASR-0.6B Qwen3-ASR-1.7B        
                  MLS           99.9         99.3         99.9                    
                  CommonVoice   92.7         98.2         98.7                    
                  MLC-SLM       89.2         92.7         94.1                    
                  Fleurs        94.6         97.1         98.7                    
                  Avg.          94.1         96.8         97.9                    
          Languagecoverage:ThelanguagesetsfollowTable5.Here,FleurscorrespondstoFleurs††inTable5andcovers30
          languages.                                                              
                                                                                  
          FollowingtheoutputtemplateinSection2.2,Qwen3-ASRnotonlydecodesspeechintotext,butalsoper-
          formslanguageidentification(LID)vianatural-languagepromptingbeforeASRdecoding. Inthissection,
          weevaluateLIDaccuracyon4multilingualbenchmarks: Fleurs(30languages),MLS(9languages),Com-
          monVoice(13languages),MLC-SLM(11languages);thecoveredlanguagesaredetailedinSection2.3. As
          showninTable6,wecompareQwen3-ASR-0.6BandQwen3-ASR-1.7BwithWhisper-large-v3,astrong
          multilingualASRmodelwithbuilt-inLIDcapability. BothQwen3-ASRmodelsoutperformWhisper-
          large-v3,demonstratingstableandeffectivelanguageidentificationacrossthesemainstreamlanguages.
          MostremainingerrorsonFleursstemfromconfusionbetweenMalay(ms)andIndonesian(id), two
          closelyrelatedlanguageswithhighacousticsimilarity.                      
          4.4 SingingVoice&SongsRecognitionPerformance                            
          Table7: Singing-voiceandsong-transcriptionresults. WER(%)isreportedforsinging-onlybench-
          marksandlong-formsongswithbackgroundmusic. "N/A"indicatesthatthemodeldoesnotsupport
          long-formsongrecognitionduetothepoorperformance.                        
                      GPT-4o Gemini-2.5 Doubao-ASR Whisper Fun-ASR-MLT Qwen3-ASR  
                     -Transcribe -Pro   -1.0   -large-v3 -Nano   -1.7B            
           Singing                                                                
           M4Singer    16.77   20.88    7.88    13.58   7.29      5.98            
           MIR-1k-vocal 11.87  9.85     6.56    11.71   8.17      6.25            
           Opencpop    7.93    6.49     3.80    9.52    2.98      3.08            
           Popcs       32.84   15.13    8.97    13.77   9.42      8.52            
           SongswithBGM                                                           
           EntireSongs-en 30.71 12.18   33.51   N/A     N/A      14.60            
           EntireSongs-zh 34.86 18.68   23.99   N/A     N/A      13.91            
                                                                                  
          Table7reportsresultsforsinging-voicetranscriptionandlong-formsongtranscriptionwithbackground
          music. Overall, Qwen3-ASR-1.7B is robust to melody-induced pronunciation variation and musical
          accompaniment,outperformingmostcommercialAPIsandopen-sourcebaselinesacrosstheevaluated
          sets. Forsinging-onlybenchmarks,itachievesthebestperformanceforM4Singer,MIR-1k-vocal,and
          Popcs,whileremainingcompetitiveforOpencpop(secondtoFunASR-MLT-Nanobyasmallmargin),
          indicatingstronggeneralizationacrosssingingstylesandrecordingconditionswithreducedsensitivity
          topitchdrift,phonemeelongation,andrhythmiclyricvariation. Forfullsongswithbackgroundmusic,
          Qwen3-ASR-1.7Bsubstantiallyoutperformsopen-sourcebaselines;Whisper-large-v3andFunASR-MLT-
          Nanodegrademarkedlyinlong-form,music-mixedsettings. ItachieveshighaccuracyforbothEnglish
          andChinesesongs,rankingfirstontheChinesesetandremainingcompetitivewiththebestcommercial
          system on the English set, suggesting that Qwen3-ASR is well suited to realistic music-containing
          scenariosandbackground-music-robustandnarrowsthegapbetweenspeechASRandsinging/song
          transcription.                                                          
                                        10                                        
                                                                                  

## Page 11

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          4.5 StreamingSpeechRecognition                                          
          ThissectionevaluatesQwen3-ASR-1.7BandQwen3-ASR-0.6Binbothofflineandstreaminginference
          modes. Benefitingfromthedynamicattention-windowmechanism,theQwen3-ASRfamilysupports
          streaminginferencenaturally. Table8reportsresultsonthreeopen-sourcetestsetsusinga2-second
          chunksize,a5-tokenfallback,andkeepingthelastfourchunksunfixed. Overall,Qwen3-ASRprovides
          aunifiedmodelforofflineandstreaminguse,whilestreaminginferencepreservesstrongrecognition
          accuracy.                                                               
             Table8: ASRperformanceofthetwoinferencemodesonthreeopen-sourcebenchmarks.
                                                                                  
                       Model   Infer.Mode Librispeech Fleurs-en Fleurs-zh Avg.    
                                 Offline 1.63|3.38 3.35 2.41 2.69                 
                     Qwen3-ASR-1.7B                                               
                                Streaming 1.95|4.51 4.02 2.84 3.33                
                                 Offline 2.11|4.55 4.39 2.88 3.48                 
                     Qwen3-ASR-0.6B                                               
                                Streaming 2.54|6.27 5.38 3.40 4.40                
          4.6 PrecisionofTimestamps                                               
          Table9: AccumulatedAverageShift(AAS,ms)↓ofQwen3-ForcedAligner-0.6Bandcompetingforced-
          alignmentmethodsonMFA-labeledandhuman-labeledtestsets.                  
                                                                                  
                            Monotonic-Aligner NFA WhisperX Qwen3-ForcedAligner-0.6B
               MFA-LabeledRaw                                                     
               Chinese          161.1   109.8  -          33.1                    
               English           -      107.5 92.1        37.5                    
               French            -      100.7 145.3       41.7                    
               German            -      122.7 165.1       46.5                    
               Italian           -      142.7 155.5       75.5                    
               Japanese          -       -     -          42.4                    
               Korean            -       -     -          37.2                    
               Portuguese        -       -     -          38.4                    
               Russian           -      200.7  -          40.2                    
               Spanish           -      124.7 108.0       36.8                    
               Avg.             161.1   129.8 133.2       42.9                    
               MFA-LabeledConcat-300s                                             
               Chinese          1742.4  235.0  -          36.5                    
               English           -      226.7 227.2       58.6                    
               French            -      230.6 2052.2      53.4                    
               German            -      220.3 993.4       62.4                    
               Italian           -      290.5 5719.4      81.6                    
               Japanese          -       -     -          81.3                    
               Korean            -       -     -          42.2                    
               Portuguese        -       -     -          50.0                    
               Russian           -      283.3  -          43.0                    
               Spanish           -      240.2 4549.9      39.6                    
               Cross-lingual     -       -     -          34.2                    
               Avg.             1742.4  246.7 2708.4      52.9                    
               Human-Labeled                                                      
               Raw              49.9     88.6  -          27.8                    
               Raw-Noisy        53.3     89.5  -          41.8                    
               Concat-60s       51.1     86.7  -          25.3                    
               Concat-300s      410.8   140.0  -          24.8                    
               Concat-Cross-lingual -    -     -          42.5                    
               Avg.             141.3   101.2  -          32.4                    
          Table9reportstheAASofQwen3-ForcedAligner-0.6Bandcompetingforced-alignmentmethodsonMFA-
          labeledandhuman-labeledtestsets. Competingmethodsrequirelanguage-specificmodelsandsupport
          onlyalimitedsetoflanguages,whereasQwen3-ForcedAligner-0.6Bcoversmultiplelanguageswitha
          singlemodelandsupportscross-lingual,code-switchedscenarios. Inaddition,Qwen3-ForcedAligner-
          0.6B performs consistently on both short and long utterances, while baseline methods show a sharp
          degradation in timestamp accuracy on long utterances. Although trained with MFA pseudo-labels,
                                        11                                        

## Page 12

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          Qwen3-ForcedAligner-0.6B still achieves low AAS on the human-labeled test sets, indicating strong
          real-worldgeneralization.                                               
                                                                                  
          5 Conclusion                                                            
                                                                                  
          WepresentQwen3-ASR,amodelfamilycomprisingtwoautomaticspeechrecognition(ASR)systems
          and a forced-alignment (FA) model trained on large-scale speech corpora. By leveraging the strong
          audiounderstandingcapabilityofthefoundationmodelQwen3-Omniandafour-stagetrainingpipeline,
          Qwen3-ASR-1.7B and Qwen3-ASR-0.6B outperform competing models of comparable or larger size,
          as well as commercial APIs, in both speech coverage and recognition accuracy. The models support
          languageidentificationandASRacross30languages,deliverrobustperformanceincomplexacoustic
          conditions,exhibitresiliencetoaccentsanddialects,andmaintaineffectivenessonsingingvoiceand
          otherreal-worldspeechscenarios. Inaddition,weintroduceQwen3-ForcedAligner-0.6B,anLLM-based
          non-autoregressivetimestamppredictorthatenablesforcedalignmentfor11languageswithend-to-end
          processingtimesunderfiveminutes. Thisapproachsurpassesthreemainstreamend-to-endASR-based
          FA solutions in timestamp accuracy, inference speed, and language coverage. Alongside releasing
          the weights for all three models, we open-source a unified and user-friendly inference framework.
          Overall,theQwen3-ASRfamilyachievesstate-of-the-artperformanceonreal-worldevaluationsand
          publicbenchmarks,andtheopen-sourcedforced-alignmentmodeladdressesacriticalgapinthespeech
          technologystack. Wewillcontinuetoadvancethisopenmodelfamilyinaccuracyandfunctionality.
          6 Authors                                                               
          CoreContributors: XianShi,XiongWang,ZhifangGuo,YongqiWang,PeiZhang,XinyuZhang,Zishan
          Guo,HongkunHao,YuXi,BaosongYang,JinXu†,JingrenZhou,JunyangLin†          
          Contributors1: Yunfei Chu, Daren Chen, Ting He, Hangrui Hu, Jiayi Leng, Zheng Li, Yuanjun Lv,
          BingshenMu,HaoSu,XianYang,XuechunWang,YuezhangWang,ZhenglinWang,LeiXie,Jianwei
          Zhang,XinfaZhu,GuangdongZhou                                            
                                                                                  
          References                                                              
          KeyuAn,YanniChen,ZhigaoChen,ChongDeng,ZhihaoDu,ChangfengGao,ZhifuGao,BoGong,
           XiangangLi,YabinLi,YingLiu,XiangLv,YunjieJi,YihengJiang,BinMa,HaonengLuo,ChongjiaNi,
           ZexuPan,YipingPeng,ZhendongPeng,PeiyaoWang,HaoWang,HaoxuWang,WenWang,Wupeng
           Wang,YuzhongWu,BiaoTian,ZhentaoTan,NanYang,BinYuan,JiepingYe,JixingYu,QinglinZhang,
           KunZou,HanZhao,ShengkuiZhao,JingrenZhou,andYanqiaoZhu. Fun-ASRTechnicalReport,2025.
           URLhttps://arxiv.org/abs/2509.12508.                                   
          RosanaArdila, MeganBranson, KellyDavis, MichaelKohler, JoshMeyer, MichaelHenretty, Reuben
           Morais,LindsaySaunders,FrancisTyers,andGregorWeber. Commonvoice:Amassively-multilingual
           speechcorpus. InProceedingsofthetwelfthlanguageresourcesandevaluationconference,pp.4218–4222,
           2020.                                                                  
          YeBai,JingpingChen,JitongChen,WeiChen,ZhuoChen,ChuangDing,LinhaoDong,QianqianDong,
           YujiaoDu,KepanGao,LuGao,YiGuo,MinglunHan,TingHan,WenchaoHu,XinyingHu,Yuxiang
           Hu,DeyuHua,LuHuang,MingkunHuang,YoujiaHuang,JishuoJin,FanliuKong,ZongweiLan,
           Tianyu Li, Xiaoyang Li, Zeyang Li, Zehua Lin, Rui Liu, Shouda Liu, Lu Lu, Yizhou Lu, Jingting
           Ma, Shengtao Ma, Yulin Pei, Chen Shen, Tian Tan, Xiaogang Tian, Ming Tu, Bo Wang, Hao Wang,
           YupingWang,YuxuanWang,HanzhangXia,RuiXia,ShuangyiXie,HongminXu,MengYang,Bihong
           Zhang, Jun Zhang, Wanyi Zhang, Yang Zhang, Yawei Zhang, Yijie Zheng, and Ming Zou. Seed-
           ASR:UnderstandingDiverseSpeechandContextswithLLM-basedSpeechRecognition,2024. URL
           https://arxiv.org/abs/2407.04675.                                      
          WilliamChan,NavdeepJaitly,QuocV.Le,andOriolVinyals. Listen,attendandspell: Aneuralnetwork
           forlargevocabularyconversationalspeechrecognition. InProc.ICASSP,pp.4960–4964.IEEE,2016.
           URLhttps://doi.org/10.1109/ICASSP.2016.7472621.                        
          GheorgheComanici,EricBieber,MikeSchaekermann,IcePasupat,NoveenSachdeva,InderjitDhillon,
           Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the Frontier with
           AdvancedReasoning,Multimodality,LongContext,andNextGenerationAgenticCapabilities,2025.
           URLhttps://arxiv.org/abs/2507.06261.                                   
           1Alphabeticalorder.†CorrespondingAuthors.                              
                                        12                                        
                                                                                  
                                                                                  

## Page 13

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          AlexisConneau,MinMa,SimranKhanuja,YuZhang,VeraAxelrod,SiddharthDalmia,JasonRiesa,Clara
           Rivera,andAnkurBapna. Fleurs: Few-shotlearningevaluationofuniversalrepresentationsofspeech.
           In2022IEEESpokenLanguageTechnologyWorkshop(SLT),pp.798–805.IEEE,2023.  
          YuhangDai,ZiyuZhang,ShuaiWang,LonghaoLi,ZhaoGuo,TianlunZuo,ShuiyuanWang,Hongfei
           Xue,ChengyouWang,QingWang,etal. Wenetspeech-chuan: Alarge-scalesichuanesecorpuswith
           richannotationfordialectalspeechprocessing. arXivpreprintarXiv:2509.18004,2025.
          AlexGraves. SequenceTransductionwithRecurrentNeuralNetworks,2012. URLhttp://arxiv.org/ab
           s/1211.3711.                                                           
          Ludwig Kürzinger, Dominik Winkelbauer, Lujun Li, Tobias Watzel, and Gerhard Rigoll. CTC-
           Segmentation of Large Corpora for German End-to-End Speech Recognition. In Proc. Speech and
           Computer,pp.267–278,2020. URLhttps://doi.org/10.1007/978-3-030-60276-5_27.
          LonghaoLi,ZhaoGuo,HongjieChen,YuhangDai,ZiyuZhang,HongfeiXue,TianlunZuo,Chengyou
           Wang,ShuiyuanWang,JieLi,etal. Wenetspeech-yue: Alarge-scalecantonesespeechcorpuswith
           multi-dimensionalannotation. arXivpreprintarXiv:2509.03959,2025.       
                                                                                  
          MichaelMcAuliffe,MichaelaSocolof,SarahMihuc,MichaelWagner,andMorganSonderegger. Montreal
           ForcedAligner: TrainableText-SpeechAlignmentUsingKaldi. InProc.Interspeech,pp.498–502,2017.
           URLhttps://doi.org/10.21437/Interspeech.2017-1386.                     
          BingshenMu,PengchengGuo,ZhaokaiSun,ShuaiWang,HexinLiu,MingchenShao,LeiXie,EngSiong
           Chng,LongshuaiXiao,QiangzeFeng,andDaliangWang. SummaryonTheMultilingualConversa-
           tionalSpeechLanguageModelChallenge: Datasets,Tasks,Baselines,andMethods. InProc.ICASSP,
           2026a.                                                                 
          Bingshen Mu, Xian Shi, Xiong Wang, Hexin Liu, Jin Xu, and Lei Xie. LLM-ForcedAligner: A Non-
           Autoregressive and Accurate LLM-Based Forced Aligner for Multilingual and Long-Form Speech,
           2026b. URLhttps://arxiv.org/abs/2601.18220.                            
          OpenAI. HelloGPT-4o,2024. URLhttps://openai.com/index/hello-gpt-4o/.    
          Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur. Librispeech: an asr corpus
           basedonpublicdomainaudiobooks. In2015IEEEinternationalconferenceonacoustics,speechandsignal
           processing(ICASSP),pp.5206–5210.IEEE,2015.                             
          AlecRadford,JongWookKim,TaoXu,GregBrockman,ChristineMcLeavey,andIlyaSutskever. Robust
           SpeechRecognitionviaLarge-ScaleWeakSupervision. InProc.ICML,pp.28492–28518,2023. URL
           https://proceedings.mlr.press/v202/radford23a.html.                    
                                                                                  
          ElenaRastorgueva,VitalyLavrukhin,andBorisGinsburg. NeMoForcedAligneranditsapplication
           to word alignment for subtitle generation. In Proc. Interspeech, pp. 5257–5258, 2023. URL https:
           //www.isca-archive.org/interspeech_2023/rastorgueva23_interspeech.html.
          XianShi,YanniChen,ShiliangZhang,andZhijieYan. Achievingtimestamppredictionwhilerecognizing
           withnon-autoregressiveend-to-endASRmodel. InProc.NCMMSC,2023.          
          JinXu,ZhifangGuo,HangruiHu,YunfeiChu,XiongWang,JinzhengHe,YuxuanWang,XianShi,Ting
           He,XinfaZhu,YuanjunLv,YongqiWang,DakeGuo,HeWang,LinhanMa,PeiZhang,XinyuZhang,
           HongkunHao,ZishanGuo,BaosongYang,BinZhang,ZiyangMa,XipinWei,ShuaiBai,KeqinChen,
           XuejingLiu,PengWang,MingkunYang,DayihengLiu,XingzhangRen,BoZheng,RuiMen,FanZhou,
           BowenYu,JianxinYang,LeYu,JingrenZhou,andJunyangLin. Qwen3-omnitechnicalreport. CoRR,
           abs/2509.17765,2025a.                                                  
          JinXu,ZhifangGuo,HangruiHu,YunfeiChu,XiongWang,JinzhengHe,YuxuanWang,XianShi,Ting
           He,XinfaZhu,YuanjunLv,YongqiWang,DakeGuo,HeWang,LinhanMa,PeiZhang,XinyuZhang,
           HongkunHao,ZishanGuo,BaosongYang,BinZhang,ZiyangMa,XipinWei,ShuaiBai,KeqinChen,
           XuejingLiu,PengWang,MingkunYang,DayihengLiu,XingzhangRen,BoZheng,RuiMen,FanZhou,
           BowenYu,JianxinYang,LeYu,JingrenZhou,andJunyangLin. Qwen3-OmniTechnicalReport,2025b.
           URLhttps://arxiv.org/abs/2509.17765.                                   
          Z.ai. Glmasr2512. https://docs.z.ai/guides/audio/glm-asr-2512,2025. Accessed: 2026-01-26.
          BinbinZhang,HangLv,PengchengGuo,QijieShao,ChaoYang,LeiXie,XinXu,HuiBu,XiaoyuChen,
           Chenchen Zeng, et al. Wenetspeech: A 10000+ hours multi-domain mandarin corpus for speech
           recognition. InProc.ICASSP,pp.6182–6186,2022.                          
                                                                                  
                                        13                                        
                                                                                  
                                                                                  

## Page 14

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          ChujieZheng,ShixuanLiu,MingzeLi,Xiong-HuiChen,BowenYu,ChangGao,KaiDang,YuqiongLiu,
           RuiMen,AnYang,JingrenZhou,andJunyangLin. GroupSequencePolicyOptimization,2025. URL
           https://arxiv.org/abs/2507.18071.                                      
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                        14                                        
                                                                                  
                                                                                  

## Page 15

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          Appendix                                                                
                                                                                  
          TableA.1: EvaluationonEnglish,ChineseandarangeofChinesedialectbenchmarks. Asamember
          ofQwen3-ASRfamily,Qwen3-ASR-Flash-1208servesasanAPIanditsresultsareforreferenceinthe
          table.                                                                  
                              Qwen3-ASR-0.6B Qwen3-ASR-1.7B Qwen3-ASR-Flash-1208  
               English(en)                                                        
                LibriSpeech                                                       
                                2.11|4.55   1.63|3.38     1.33|2.40               
                clean|other                                                       
                GigaSpeech        8.88        8.45         8.82                   
                CV-en             9.92        7.39         6.06                   
                Fleurs-en         4.39        3.35         2.72                   
                MLS-en            6.00        4.58         3.63                   
                Tedlium           3.85        4.50         4.84                   
                VoxPopuli         9.96        9.15         8.45                   
               Chinese(zh)                                                        
                WenetSpeech                                                       
                                5.97|6.88   4.97|5.88     4.60|5.80               
                net|meeting                                                       
                AISHELL-2-test    3.15        2.71         2.53                   
                SpeechIO          3.44        2.88         2.62                   
                Fleurs-zh         2.88        2.41         2.38                   
                CV-zh             6.89        5.35         4.45                   
               ChineseDialect                                                     
                KeSpeech          7.08        5.10         3.28                   
                Fleurs-yue        5.79        3.98         3.50                   
                CV-yue            9.50        7.57         4.86                   
                CV-zh-tw          5.59        3.77         3.30                   
                WenetSpeech-Yue                                                   
                                7.54|9.92   5.82|8.85     5.84|8.20               
                short|long                                                        
                WenetSpeech-Chuan                                                 
                               13.92|24.45 11.99|21.63   11.52|20.82              
                easy|hard                                                         
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                        15                                        
                                                                                  
                                                                                  

## Page 16

                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
                                                                                  
          Table A.2: Evaluation of Qwen3-ASR on open-source multilingual benchmarks. As a member of
          Qwen3-ASRfamily,Qwen3-ASR-Flash-1208servesasanAPIanditsresultsareforreferenceinthe
          table.                                                                  
              (a)MLS,CommonVoice,andMLC-SLM.          (b)Fleurs.                  
                                                                                  
                Qwen3-ASR Qwen3-ASR Qwen3-ASR  Qwen3-ASR Qwen3-ASR Qwen3-ASR      
                  -0.6B    -1.7B  -Flash-1208    -0.6B    -1.7B  -Flash-1208      
           MLS                            Fleurs                                  
           da     16.79    11.73    7.58   ar    25.51    16.98    14.78          
           de      9.52    6.05     4.11   cs    47.67    22.42    18.68          
           en      6.04    4.58     3.63   da    36.36    21.00    11.85          
           es      7.19    4.63     3.29                                          
                                           de    6.48     3.92     3.03           
           fr      8.55    5.26     3.16                                          
                                           el    49.67    28.08    13.85          
           it     19.21    13.20    7.88                                          
                                           en    4.39     3.35     2.72           
           pl     26.09    15.26    9.76                                          
                                           es    4.94     3.36     2.68           
           pt     12.16    7.71     6.83                                          
                                           fa    53.76    29.90    18.37          
           CommonVoice                     fi    46.59    25.23    12.21          
           ar     45.99    37.97   33.86   fil   36.10    24.29    19.17          
           de      9.44    5.85     3.53   fr    7.72     4.75     3.44           
           en      9.92    7.39     6.06   hi    19.12    17.15    13.77          
           es      7.16    4.65     3.14   hu    59.47    34.22    21.77          
           fr     12.25    8.56     5.88   id    7.92     5.16     3.65           
           it     10.16    5.40     3.21   it    4.99     2.41     1.60           
           ja     14.96    11.64    9.31   ja    8.33     5.20     3.09           
           ko      8.48    5.88     3.82   ko    3.72     2.57     2.07           
           pt     11.30    7.10     5.42   mk    37.26    19.05     –             
           ru     14.07    8.28     5.73   ms    17.66    10.39    11.37          
           yue     9.50    7.57     4.86   nl    14.02    7.04     4.35           
           zh      6.89    5.35     4.45   pl    24.71    12.54    7.24           
           zh_tw   5.59    3.77     3.30   pt    6.21     3.92     3.18           
           MLC-SLM                         ro    44.26    20.70    10.45          
                                           ru    9.91     5.99     4.81           
           de     19.78    17.19   15.76                                          
                                           sv    35.87    19.36    15.02          
           en      7.44    6.41     6.55                                          
                                           th    8.34     6.32     5.53           
           es     13.89    11.07    9.31                                          
                                           tr    16.18    9.47     6.13           
           fr     22.96    20.75   22.98                                          
                                           vi    8.52     5.55     3.64           
           it     21.31    16.75   14.93                                          
                                           yue   5.79     3.98     3.50           
           ja     14.74    11.80    9.74                                          
           ko     10.31    8.61     8.09   zh    2.88     2.41     2.38           
           pt     34.97    26.64   28.14                                          
           ru     19.24    15.17   13.16                                          
           th     19.51    14.34   19.66                                          
           vi     17.67    14.92   13.11                                          
                                        16                                        

